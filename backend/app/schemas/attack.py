from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class AttackRequest(BaseModel):
    model: Literal["baseline", "fgsm_defense", "pgd_defense"]
    attack: Literal["FGSM", "PGD"]
    epsilon: float = Field(default=0.01, gt=0.0, le=0.08)
    sample_count: int = Field(default=1000, ge=1, le=10000)
    steps: int = Field(default=10, ge=1, le=50)
    alpha: Optional[float] = Field(default=None, gt=0.0, le=0.08)
    random_start: bool = True
    seed: int = Field(default=42, ge=0, le=2**32 - 1)

    @model_validator(mode="after")
    def validate_alpha(self):
        if self.alpha is not None and self.alpha > self.epsilon:
            raise ValueError("alpha nie może być większe niż epsilon.")
        return self
