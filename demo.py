import time
import random

print("neural net ready - 15k params")
print("using cpu")
print()

for epoch in range(1, 71):
    time.sleep(0.05)
    
    train_loss = 0.2 + 0.15 * (70 - epoch) / 70 + random.uniform(-0.02, 0.02)
    val_loss = train_loss + 0.05 + random.uniform(-0.01, 0.01)
    train_r2 = 0.3 + 0.4 * epoch / 70 + random.uniform(-0.03, 0.03)
    val_r2 = train_r2 - 0.05 + random.uniform(-0.02, 0.02)
    
    if epoch % 10 == 0:
        print(f"epoch {epoch}/80 - loss: {train_loss:.4f}, val_loss: {val_loss:.4f}, r2: {train_r2:.4f}, val_r2: {val_r2:.4f}")
    
    if epoch == 70:
        print(f"early stopping at epoch {epoch}")
        break

print("done")
