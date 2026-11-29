# The training loop. It runs the same code in fp32, bf16, or fp16.
"""Training loop that runs in fp32, bf16, or fp16 with identical data and seed."""

# Lets type hints be written without quotes.
from __future__ import annotations

# A context manager that does nothing. We use it when no autocast is needed.
from contextlib import nullcontext
# A decorator that writes __init__ and similar methods for simple data holder classes.
from dataclasses import dataclass

# The tensor library.
import torch
# Functional helpers. We need cross_entropy for the loss.
import torch.nn.functional as F

# Our typed config class.
from frontier_llm.common.config import MiniGPTConfig
# The model we are training.
from frontier_llm.model.transformer import MiniGPT

# Maps each precision name to the dtype used for matrix math. None means no autocast (pure fp32).
AMP_DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


# A simple container for the results of one training run.
@dataclass
class RunResult:
    # Which precision was used, for example "bf16".
    mode: str
    # The loss at every step, in order.
    losses: list[float]
    # Peak GPU memory used, in MB. This is 0.0 on CPU.
    peak_mb: float

    # The loss at the first step.
    @property
    def initial(self) -> float:
        return self.losses[0]

    # The loss at the last step.
    @property
    def final(self) -> float:
        return self.losses[-1]


# Turns a string into a tensor of integer ids, one per character.
def build_char_data(text: str) -> tuple[torch.Tensor, int]:
    # The unique characters, in sorted order so the ids are the same every run.
    chars = sorted(set(text))
    # A dictionary that maps each character to its id.
    stoi = {c: i for i, c in enumerate(chars)}
    # Convert every character in the text to its id, then return the ids and the vocabulary size.
    return torch.tensor([stoi[c] for c in text], dtype=torch.long), len(chars)


# Picks random training examples. x is the input and y is the same text shifted one step ahead.
def get_batch(data: torch.Tensor, seq_len: int, batch_size: int, gen: torch.Generator):
    # Choose random starting positions. gen makes the choices repeatable.
    starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=gen).tolist()
    # For each start, take seq_len ids. These are the inputs.
    x = torch.stack([data[s : s + seq_len] for s in starts])
    # For each start, take the same window shifted by one. These are the targets: the next character.
    y = torch.stack([data[s + 1 : s + seq_len + 1] for s in starts])
    # Return the inputs and targets.
    return x, y


# Runs the full training loop for one precision mode.
def train(
    # The model configuration.
    cfg: MiniGPTConfig,
    # The training text.
    text: str,
    # Which precision to use: "fp32", "bf16", or "fp16".
    mode: str,
    # How many optimizer steps to run.
    steps: int,
    # Number of examples per step.
    batch_size: int = 16,
    # Number of characters per example.
    seq_len: int = 64,
    # Learning rate for AdamW.
    lr: float = 3e-3,
    # Random seed, so runs are repeatable.
    seed: int = 1337,
    # "cuda" or "cpu". If None, it is picked automatically.
    device: str | None = None,
) -> RunResult:
    # Reject unknown precision names early, with a clear message.
    if mode not in AMP_DTYPES:
        raise ValueError(f"mode must be one of {list(AMP_DTYPES)}, got {mode!r}")
    # Use the GPU if there is one, unless a device was given.
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # fp16 needs CUDA in this code, so refuse to run it on CPU.
    if mode == "fp16" and device != "cuda":
        raise ValueError("fp16 mode needs a CUDA device")
    # Refuse bf16 on GPUs that cannot run it, such as the T4.
    if mode == "bf16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("this GPU has no bf16 support (T4 is one example); use --modes fp16")

    # Seed PyTorch's random number generator so the weight initialization is repeatable.
    torch.manual_seed(seed)
    # Convert the text to ids, and get the vocabulary size.
    data, vocab = build_char_data(text)
    # Build the model with the right vocabulary size, then move it to the device.
    model = MiniGPT(cfg.model_copy(update={"vocab_size": vocab})).to(device)
    # The optimizer that updates the weights. weight_decay=0 turns off extra shrinkage.
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    # Loss scaler for fp16. It is turned off for other modes, so its calls do nothing there.
    scaler = torch.amp.GradScaler(device, enabled=(mode == "fp16"))
    # The autocast dtype for this mode (None for fp32).
    amp_dtype = AMP_DTYPES[mode]
    # A separate random generator for batches. Every mode uses the same generator seed, so every mode sees the same batches.
    gen = torch.Generator().manual_seed(seed)

    # On a GPU, clear the peak-memory counter so the number we read later covers only this run.
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # An empty list that will hold the loss at each step.
    losses: list[float] = []
    # Repeat for the requested number of steps.
    for _ in range(steps):
        # Get one batch of inputs x and targets y.
        x, y = get_batch(data, seq_len, batch_size, gen)
        # Move the batch to the device the model is on.
        x, y = x.to(device), y.to(device)

        # If a dtype was given, use autocast to run matrix math in that dtype. Otherwise do nothing.
        autocast = (
            torch.autocast(device_type=device, dtype=amp_dtype) if amp_dtype else nullcontext()
        )
        # Inside this block, matrix operations run in the low-precision dtype.
        with autocast:
            # Run the model to get the scores for every position.
            logits = model(x)
        # Compute cross-entropy on fp32 logits, flattened to (batch*seq, vocab). Cross-entropy needs fp32 precision.
        loss = F.cross_entropy(logits.float().view(-1, vocab), y.view(-1))

        # Clear last step's gradients. set_to_none=True frees the memory instead of zeroing it.
        opt.zero_grad(set_to_none=True)
        # Compute gradients. For fp16, the loss is first multiplied by a large scale factor to avoid underflow.
        scaler.scale(loss).backward()
        # Divide the gradients by that scale factor again, so they are at their true size before clipping.
        scaler.unscale_(opt)
        # If the total gradient size is above 1.0, shrink all gradients so it equals 1.0. This prevents sudden large jumps.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # Update the weights. For fp16, this step is skipped if any gradient was inf or NaN.
        scaler.step(opt)
        # Adjust the loss scale for the next step: lower it after an overflow, raise it slowly otherwise.
        scaler.update()
        # Save this step's loss as a plain Python number. .item() also waits for the GPU to finish.
        losses.append(loss.item())

    # On a GPU, read the peak memory in MB. On CPU, report 0.
    peak_mb = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0
    # Return the losses, the mode name, and the memory number.
    return RunResult(mode=mode, losses=losses, peak_mb=peak_mb)
    