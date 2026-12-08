from crypto_trading.security import redact_secrets, validate_input
import pandas as pd
import numpy as np

def test_redact():
    text = "sk-abc123def456ghi789jkl012mno345"
    assert "***" in redact_secrets(text)

def test_validate():
    df = pd.DataFrame({"close": [1,2,3]*20, "high": [1.1]*60, "low": [0.9]*60, "volume": [100]*60})
    assert validate_input(df)
