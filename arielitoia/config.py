from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 96
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    ff_mult: int = 4

    def __post_init__(self):
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd debe ser divisible por n_head")
        if self.vocab_size < 8:
            raise ValueError("El vocabulario es demasiado pequeño")
        if self.block_size < 8:
            raise ValueError("block_size debe ser al menos 8")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        return cls(**values)

    @classmethod
    def phone_tiny(cls, vocab_size: int):
        """Perfil inicial conservador para teléfonos Android."""
        return cls(vocab_size=vocab_size, block_size=128, n_layer=2, n_head=4, n_embd=64)

    @classmethod
    def phone_small(cls, vocab_size: int):
        """Perfil experimental mayor; requiere más RAM y tiempo."""
        return cls(vocab_size=vocab_size, block_size=128, n_layer=4, n_head=4, n_embd=128)
