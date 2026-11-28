
import torch
import os


class Trainer:

    def __init__(self, model, train_loader, eval_loader, optimizer, device):
        self.model = model
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.optimizer = optimizer
        self.device = device

        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.start_epoch = 0

    def save_checkpoint(self, epoch, path="checkpoint.pth"):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict()
        }

        torch.save(checkpoint, path)
        print(f"Checkpoint saved after epoch {epoch + 1}")

    def load_checkpoint(self, path="checkpoint.pth"):

        if os.path.exists(path):

            checkpoint = torch.load(path, map_location=self.device)

            self.model.load_state_dict(checkpoint["model_state_dict"])

            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            for state in self.optimizer.state.values():
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to(self.device)

            self.start_epoch = checkpoint["epoch"] + 1

            print(f"Resuming from epoch {self.start_epoch + 1}")
            
    def train(self, epochs):
        self.model.to(self.device)

        for epoch in range(self.start_epoch, epochs):

            self.model.train()
            total_loss = 0

            for x, y in self.train_loader:
                x = x.to(self.device)
                y = y.to(self.device)

                logits = self.model(x)

                loss = self.loss_fn(
                    logits.flatten(0, 1),
                    y.flatten()
                )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(self.train_loader)

            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Train Loss: {avg_loss:.4f}"
            )

            # Save checkpoint after every epoch
            self.save_checkpoint(epoch)

    def evaluate(self):
        self.model.eval()

        total_loss = 0

        with torch.no_grad():
            for x, y in self.eval_loader:
                x = x.to(self.device)
                y = y.to(self.device)

                logits = self.model(x)

                loss = self.loss_fn(
                    logits.flatten(0, 1),
                    y.flatten()
                )

                total_loss += loss.item()

        return total_loss / len(self.eval_loader)
