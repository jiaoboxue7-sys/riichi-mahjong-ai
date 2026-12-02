"""Continue mixed-opponent training from the completed 80-game checkpoint."""
from pathlib import Path

import train_v6_mixed

train_v6_mixed.START = Path(__file__).resolve().parent / 'rl_runs/v6_mixed_80/update_0005.pth'

if __name__ == '__main__':
    train_v6_mixed.main()
