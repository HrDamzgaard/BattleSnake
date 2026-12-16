"""Task: define an RNN and a linear layer to predict the next x actions.

Input: (batch, HISTORY, number of features).
1. Use nn.RNN(..., batch_first=True).
2. Select the last output: outputs[:, -1, :].
3. Apply nn.Linear(hidden_size, future * 4).
4. Reshape to (batch, future, 4). Return LOGITS, not softmax probabilities.
The supplied pipeline handles training, validation and plotting.
"""
from torch import nn
import torch


class StudentRNN(nn.Module):
    def __init__(self, input_size, hidden_size, future):
        super().__init__()
        
        self.future = future
        
        self.rnn = nn.RNN(
            input_size,
            hidden_size,
            batch_first=True
        )
        
        self.output = nn.Linear(
            hidden_size,
            future * 4
        )

    def forward(self, observations):
        
        outputs, hidden = self.rnn(observations)
        
        last_output = outputs[:, -1, :]
        
        logits = self.output(last_output)
        
        return logits.reshape(
            observations.shape[0],
            self.future,
            4
        )

class StudentMLP(nn.Module):
    def __init__(self, input_size, hidden_size, future):
        super().__init__()
        
        import settings as cfg
        
        self.future = future
        
        self.flatten = nn.Flatten(start_dim=1)
        
        self.hidden = nn.Linear(input_size * cfg.HISTORY, hidden_size)
        
        self.activation = nn.ReLU()
        
        self.output = nn.Linear(hidden_size, future * 4)
        
    def forward(self, observations):
        flattened = self.flatten(observations)
        
        hidden = self.activation(self.hidden(flattened))
        
        logits = self.output(hidden)
        
        return logits.reshape(observations.shape[0],self.future, 4)
                
class StudentCurrentMLP(nn.Module):
    def __init__(self, input_size, hidden_size, future):
        super().__init__()
        
        self.future = future
        
        self.hidden = nn.Linear(input_size, hidden_size)
        
        self.activation = nn.ReLU()
        
        self.output = nn.Linear(hidden_size, future * 4)
        
    def forward(self, observations):
        current_state = observations[:, -1, :]
        
        hidden = self.activation(self.hidden(current_state))
        
        logits = self.output(hidden)
        
        return logits.reshape(observations.shape[0], self.future, 4)

class StudentAutoregressiveRNN(nn.Module):

    def __init__(self, input_size, hidden_size, future):
        super().__init__()

        self.future = future

        # Encode the observed history.
        self.encoder = nn.RNN(
            input_size,
            hidden_size,
            batch_first=True
        )

        # Four movement tokens and one START token.
        self.decoder = nn.RNNCell(
            input_size=5,
            hidden_size=hidden_size
        )

        # Predict four possible movement actions.
        self.output = nn.Linear(
            hidden_size,
            4
        )

    def forward(self, observations):

        batch_size = observations.shape[0]

        # Encode the observed history.
        _, hidden = self.encoder(observations)

        # Remove the recurrent layer dimension.
        hidden = hidden[-1]

        # START token has index 4.
        previous_action = torch.full(
            (batch_size,),
            4,
            dtype=torch.long,
            device=observations.device
        )

        predictions = []

        for step in range(self.future):

            # Convert the previous action to one-hot format.
            decoder_input = torch.nn.functional.one_hot(
                previous_action,
                num_classes=5
            ).to(observations.dtype)

            # Update the decoder hidden state.
            hidden = self.decoder(
                decoder_input,
                hidden
            )

            # Predict the next action.
            logits = self.output(hidden)

            predictions.append(logits)

            # Feed the predicted action into the next step.
            previous_action = logits.argmax(dim=-1)

        # Return shape: (batch, future, actions).
        return torch.stack(predictions, dim=1)

ActionRNN = StudentRNN
ActionMLP = StudentMLP
CurrentMLP = StudentCurrentMLP

ActionAutoregressiveRNN = StudentAutoregressiveRNN

if __name__ == '__main__':
    import sys
    from supplied_pipeline import train_cli

    # OPT5B [DONE]: Train autoregressive RNN.
    if '--autoregressive' in sys.argv:
        sys.argv.remove('--autoregressive')
        train_cli(
            'autoregressive_rnn',
            ActionAutoregressiveRNN
        )

    elif '--current-mlp' in sys.argv:
        sys.argv.remove('--current-mlp')
        train_cli('current_mlp', CurrentMLP)

    elif '--mlp' in sys.argv:
        sys.argv.remove('--mlp')
        train_cli('mlp', ActionMLP)

    else:
        train_cli('rnn', ActionRNN)