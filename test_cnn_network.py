
import torch

from step_0_cnn_state_attributes import (
    INPUT_SHAPE,
    ACTIONS,
)

from step_2_cnn_train_network import DirectionNetwork

model = DirectionNetwork()
model.eval()

print("=== CNN ARCHITECTURE ===")
print(model)

# Create a dummy batch of four game states.
inputs = torch.zeros(
    (4, *INPUT_SHAPE),
    dtype=torch.float32,
)

print("\n=== INPUT ===")
print("Input shape:", tuple(inputs.shape))

print("\n=== FEATURE EXTRACTION ===")

with torch.inference_mode():

    features = inputs

    for layer in model.features:
        features = layer(features)

        print(
            layer.__class__.__name__,
            "->",
            tuple(features.shape),
        )

    print("\n=== CLASSIFICATION ===")

    outputs = features

    for layer in model.classifier:
        outputs = layer(outputs)

        print(
            layer.__class__.__name__,
            "->",
            tuple(outputs.shape),
        )

    predictions = model(inputs)

# Count trainable parameters.
parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\n=== MODEL STATISTICS ===")
print("Trainable parameters:", parameters)
print("Output shape:", tuple(predictions.shape))
print("Output actions:", ACTIONS)

# Validate architecture.
assert tuple(inputs.shape) == (4, 15, 11, 11)
assert tuple(features.shape) == (4, 16, 2, 2)
assert tuple(predictions.shape) == (4, 4)
assert parameters == 22976
assert torch.isfinite(predictions).all()
assert torch.allclose(outputs, predictions)

print("\nAll CNN architecture tests passed.")

# TODO OPT3B [DONE]:
# Previously validated the architecture without pooling.

# TODO OPT4A [PENDING]:
# Validate restored CNN-V3 architecture for CNN-V5.

print("\n=== RESTORED ARCHITECTURE VALIDATION ===")

# Count average pooling layers.
pooling_layers = sum(
    isinstance(layer, torch.nn.AvgPool2d)
    for layer in model.modules()
)

assert pooling_layers == 2

# Ensure no max pooling layers are used.
assert not any(
    isinstance(layer, torch.nn.MaxPool2d)
    for layer in model.modules()
)

# Validate classifier dimensions.
assert model.classifier[1].in_features == 64
assert model.classifier[1].out_features == 120

print("Pooling layers:", pooling_layers)
print("Flattened feature size: 64")
print("Original pooling architecture restored.")

# Reuse the previously calculated parameter count.
assert parameters == 22976

print("Total trainable parameters:", parameters)
print("CNN-V5 architecture validation passed.")
