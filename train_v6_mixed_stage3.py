"""Start or resume a mixed-opponent run from the completed 400-game model."""
from pathlib import Path

import train_v6_mixed

train_v6_mixed.START = Path(__file__).resolve().parent / 'rl_runs/v6_mixed_next400/update_0025.pth'

if __name__ == '__main__':
    train_v6_mixed.main()
