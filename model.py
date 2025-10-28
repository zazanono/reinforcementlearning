import torch

class PolicyGradient(torch.nn.Module):
    def __init__(self, num_features, num_actions):
        super().__init__()
        self.linear = torch.nn.Linear(num_features, num_actions)
        torch.nn.init.xavier_uniform_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    @staticmethod
    def np_to_tensor(x):
        t = torch.as_tensor(x, dtype=torch.float32)

        if len(x.shape) == 1:
            t = t.unsqueeze(0)

        return t

    def forward(self, states):
        return self.linear(states)

    def get_action(self, states):
        torch_states = self.np_to_tensor(states)
        logits = self.forward(states)
        policy = torch.distributions.Categorical(logits=logits)

        action = policy.sample()
        return action.item()

    def train_step(self, states_np, actions_np, rewards_np):
        states_np = self.np_to_tensor(states_np)
        actions_np = self.np_to_tensor(actions_np)
        rewards_np = self.np_to_tensor(rewards_np)

        normalize_rewards = (rewards_np - rewards_np.mean()) / (rewards_np.std() + 1e-8)
