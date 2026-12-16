"""Student experiment settings. Change FUTURE to predict the next x actions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECORDING = ROOT / 'data' / 'solo_trajectories.json.gz'
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
HISTORY = 8
FUTURE = 3
HIDDEN = 64
EPOCHS = 25
BATCH_SIZE = 128
LEARNING_RATE = 0.001
SPLIT_SEED = 42
ACTIONS = ['up', 'down', 'left', 'right']
DELTAS = [(0, 1), (0, -1), (-1, 0), (1, 0)]
FEATURES = ['head_x',
            'head_y',
            'food_dx',
            'food_dy',
            'health',
            'length',
            'safe_up',
            'safe_down',
            'safe_left',
            'safe_right',
            
            'space_up',
            'space_down',
            'space_left',
            'space_right',]

OPPONENT_FEATURES = FEATURES + [
    'other_head_dx',
    'other_head_dy',
    'other_head_distance',
    'other_health',
    'other_length',
    'length_difference',
    'other_food_distance',
    'food_distance_advantage',
    'other_body_up',
    'other_body_down',
    'other_body_left',
    'other_body_right',
    'head_risk_up',
    'head_risk_down',
    'head_risk_left',
    'head_risk_right'
]

OPPONENT_DATA = DATA / 'opponent'
OPPONENT_MODELS = MODELS / 'opponent'
OPPONENT_RESULTS = RESULTS / 'opponent'

OPPONENT_RECORDING = DATA / 'opponent_trajectories.json.gz'

if HISTORY < 1 or not 1 <= FUTURE <= 5:
    raise ValueError('Use HISTORY >= 1 and FUTURE between 1 and 5 (the baseline enumerates paths).')
