import torch
import torch.nn as nn
import numpy as np

from battery_models.rul_data import prepare_rul_data


class RULLSTM(nn.Module):
    def __init__(self, input_size=6, hidden_size=32):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        output = output[:, -1, :]

        return self.fc(output).squeeze(1)


# -------------------------------------------------
# Prepare data
# -------------------------------------------------

(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    feature_scaler,
    rul_scaler
) = prepare_rul_data(sequence_length=10)


X_train = torch.tensor(X_train)
X_val = torch.tensor(X_val)
X_test = torch.tensor(X_test)

y_train = torch.tensor(y_train)
y_val = torch.tensor(y_val)
y_test = torch.tensor(y_test)


print("Training RUL LSTM v2...")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# -------------------------------------------------
# Model
# -------------------------------------------------

model = RULLSTM()

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)


# -------------------------------------------------
# Training
# -------------------------------------------------

epochs = 500

best_val_loss = float("inf")
best_state = None

patience = 50
patience_counter = 0


for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    prediction = model(X_train)

    train_loss = criterion(
        prediction,
        y_train
    )

    train_loss.backward()

    optimizer.step()


    # -----------------------------
    # Validation
    # -----------------------------

    model.eval()

    with torch.no_grad():

        val_prediction = model(X_val)

        val_loss = criterion(
            val_prediction,
            y_val
        ).item()


    # -----------------------------
    # Save best model
    # -----------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

        patience_counter = 0

    else:

        patience_counter += 1


    if (epoch + 1) % 25 == 0:

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Train Loss: {train_loss.item():.6f} - "
            f"Val Loss: {val_loss:.6f}"
        )


    # -----------------------------
    # Early stopping
    # -----------------------------

    if patience_counter >= patience:

        print(
            f"\nEarly stopping at epoch {epoch + 1}"
        )

        break


# -------------------------------------------------
# Restore best model
# -------------------------------------------------

if best_state is not None:

    model.load_state_dict(best_state)


# -------------------------------------------------
# Final test evaluation
# -------------------------------------------------

model.eval()

with torch.no_grad():

    predictions_scaled = model(X_test).numpy()


# Convert predictions back to actual RUL cycles

predictions = rul_scaler.inverse_transform(
    predictions_scaled.reshape(-1, 1)
).flatten()


actual = rul_scaler.inverse_transform(
    y_test.numpy().reshape(-1, 1)
).flatten()


# RUL cannot be negative

predictions = np.maximum(
    predictions,
    0
)


# -------------------------------------------------
# Metrics
# -------------------------------------------------

mae = np.mean(
    np.abs(actual - predictions)
)

rmse = np.sqrt(
    np.mean(
        (actual - predictions) ** 2
    )
)


print("\n===== RUL V2 RESULTS =====")

print(
    "MAE:",
    round(float(mae), 2),
    "cycles"
)

print(
    "RMSE:",
    round(float(rmse), 2),
    "cycles"
)


print("\nSample predictions:")

for i in range(
    min(18, len(actual))
):

    print(
        f"Actual: {actual[i]:.1f} | "
        f"Predicted: {predictions[i]:.1f}"
    )


# -------------------------------------------------
# Save model
# -------------------------------------------------

torch.save(
    {
        "model_state_dict": model.state_dict(),

        "input_size": 6,

        "hidden_size": 32,

        "sequence_length": 10,

        "feature_scaler_mean":
            feature_scaler.mean_,

        "feature_scaler_scale":
            feature_scaler.scale_,

        "rul_scaler_mean":
            rul_scaler.mean_,

        "rul_scaler_scale":
            rul_scaler.scale_
    },
    "data/rul_lstm_v2.pth"
)


print(
    "\nModel saved: "
    "data/rul_lstm_v2.pth"
)
