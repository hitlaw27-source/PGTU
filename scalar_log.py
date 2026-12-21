"""Keep scalar logs available when TensorBoard is missing or incompatible."""

from pathlib import Path
import warnings


class CsvWriter:
    def __init__(self, directory):
        self.stream = (Path(directory) / "scalars.csv").open("a", encoding="utf8", buffering=1)
        if self.stream.tell() == 0:
            self.stream.write("step,tag,value\n")

    def add_scalar(self, tag, value, step):
        self.stream.write(f"{step},{tag},{float(value)}\n")

    def close(self):
        self.stream.close()


def open_writer(directory):
    Path(directory).mkdir(parents=True, exist_ok=True)
    try:
        from torch.utils.tensorboard import SummaryWriter
    except (ImportError, AttributeError) as error:
        warnings.warn(f"TensorBoard unavailable ({error}). Writing scalars.csv.")
        return CsvWriter(directory)
    return SummaryWriter(directory)
