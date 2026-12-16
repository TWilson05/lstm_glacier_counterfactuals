import torch
import torch.nn as nn

class StandardLSTM(nn.Module):
    def __init__(self, dyn_input_size, stat_input_size, hidden_size, dropout=0.4):
        super().__init__()
        # The standard LSTM receives dynamic + static features combined
        total_input_size = dyn_input_size + stat_input_size
        
        self.lstm = nn.LSTM(input_size=total_input_size, 
                            hidden_size=hidden_size, 
                            batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x_dyn, x_stat):
        return self.fc(self.dropout(self.encode(x_dyn, x_stat)))

    def encode(self, x_dyn, x_stat):
        # x_dyn:  (Batch, Seq_Len, Dyn_Features)
        # x_stat: (Batch, Stat_Features)
        
        # 1. Repeat static features across the entire sequence length
        seq_len = x_dyn.shape[1]
        x_stat_repeated = x_stat.unsqueeze(1).repeat(1, seq_len, 1)
        
        # 2. Concatenate them together -> (Batch, Seq_Len, Total_Features)
        x_combined = torch.cat([x_dyn, x_stat_repeated], dim=-1)
        
        # 3. Pass through standard LSTM
        out, (h_n, c_n) = self.lstm(x_combined)
        
        # 4. Grab the output from the final timestep, apply dropout, and predict
        return out[:, -1, :]


class MultiTaskLSTM(StandardLSTM):
    """LSTM with daily streamflow and glacier runoff, both in basin mm/day.

    The traditional head learns g(h) in metres/day over glacier area:
    volume [MCM/day] = glacier_area_km2 * g(h). Convert that volume to
    basin mm/day for comparison with streamflow and monthly targets.
    Counterfactual runoff is Q(factual) - Q(zero glacier cover).
    Signed predictions are retained because the targets represent net mass loss.
    """

    def __init__(self, dyn_input_size, stat_input_size, hidden_size,
                 approach, glacier_feature_index, glacier_zero_normalized,
                 dropout=0.4):
        super().__init__(dyn_input_size, stat_input_size, hidden_size, dropout)
        if approach not in ("traditional", "counterfactual"):
            raise ValueError("Unknown multi-task approach")
        if not 0 <= glacier_feature_index < stat_input_size:
            raise ValueError("glacier_feature_index is outside static features")
        self.approach = approach
        self.glacier_feature_index = glacier_feature_index
        self.register_buffer("glacier_zero_normalized",
                             torch.tensor(float(glacier_zero_normalized)))
        if approach == "traditional":
            self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x_dyn, x_stat):
        """Keep the existing streamflow-only prediction interface."""
        return super().forward(x_dyn, x_stat)[:, :1]

    def forward_tasks(self, x_dyn, x_stat, glacier_area_km2, basin_area_km2):
        factual_h = self.encode(x_dyn, x_stat)
        if self.approach == "traditional":
            outputs = self.fc(self.dropout(factual_h))
            glacier_volume = glacier_area_km2 * outputs[:, 1:2]
            return outputs[:, :1], glacier_volume * 1000.0 / basin_area_km2

        cf_static = x_stat.clone()
        cf_static[:, self.glacier_feature_index] = self.glacier_zero_normalized
        cf_h = self.encode(x_dyn, cf_static)
        # A shared dropout mask preserves the factual/counterfactual contrast,
        # including exactly zero runoff for identical (non-glacierized) inputs.
        dropout_mask = self.dropout(torch.ones_like(factual_h))
        factual = self.fc(factual_h * dropout_mask)
        counterfactual = self.fc(cf_h * dropout_mask)
        glacier = torch.where(glacier_area_km2 > 0, factual - counterfactual,
                              torch.zeros_like(factual))
        return factual, glacier

class EALSTM(nn.Module):
    def __init__(self, input_dim_dyn, input_dim_stat, hidden_dim=256, dropout=0.4):
        super(EALSTM, self).__init__()
        self.input_dim_dyn = input_dim_dyn
        self.input_dim_stat = input_dim_stat
        self.hidden_dim = hidden_dim
        
        # 1. Static Input Gate (Calculated once from Basin Attributes)
        self.input_gate_net = nn.Linear(input_dim_stat, hidden_dim)
        
        # 2. Dynamic Gates (Forget, Cell Update, Output)
        # These take [Current Weather + Previous Hidden State]
        combined_dim = input_dim_dyn + hidden_dim
        self.w_f = nn.Linear(combined_dim, hidden_dim)
        self.w_g = nn.Linear(combined_dim, hidden_dim)
        self.w_o = nn.Linear(combined_dim, hidden_dim)
        
        # 3. Output Head
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x_dyn, x_stat):
        """
        x_dyn: (Batch, 365, 3) -> [Precip, Tmax, Tmin]
        x_stat: (Batch, 3) -> [Area, Glacier%, Elev]
        """
        batch_size, seq_len, _ = x_dyn.size()
        
        # Step A: Compute the Static Input Gate (i)
        # This acts as a 'filter' for the weather data based on basin properties
        i = torch.sigmoid(self.input_gate_net(x_stat))
        
        # Step B: Initialize hidden (h) and cell (c) states
        h = torch.zeros(batch_size, self.hidden_dim).to(x_dyn.device)
        c = torch.zeros(batch_size, self.hidden_dim).to(x_dyn.device)
        
        # Step C: The Temporal Loop (365 days)
        for t in range(seq_len):
            x_t = x_dyn[:, t, :]
            # Concatenate today's weather with yesterday's hidden state
            combined = torch.cat((x_t, h), dim=1)
            
            # Compute dynamic gates
            f = torch.sigmoid(self.w_f(combined))
            g = torch.tanh(self.w_g(combined))
            o = torch.sigmoid(self.w_o(combined))
            
            # Update Cell State (c) and Hidden State (h)
            # This is the core EA-LSTM equation
            c = f * c + i * g
            h = o * torch.tanh(c)
            
        # Step D: Final Prediction for the next day
        return self.head(self.dropout(h))
