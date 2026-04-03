#!/usr/bin/env python3
"""
Visualización del entrenamiento GNN — NeoPath
Uso: agregar GNNVisualizer al script de entrenamiento
y llamar sus métodos en el loop de train_supervised.

Cómo integrar:
    viz = GNNVisualizer(save_dir="plots")
    viz.patch_trainer(trainer)   # ← una línea
    trainer.train_supervised(...)
    viz.save_all()               # ← una línea
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Optional
import types


# ─────────────────────────────────────────────────────────────
# COLORES — tema claro
# ─────────────────────────────────────────────────────────────
BG_DARK   = '#ffffff'   # fondo exterior blanco
BG_CARD   = '#f7f8fa'   # fondo de cada subplot
BG_CARD2  = '#eef0f3'   # líneas de grid
BORDER    = '#d0d4db'   # bordes de ejes
TEXT_PRI  = '#1a1d23'   # texto principal
TEXT_SEC  = '#5a6070'   # texto secundario
C_BLUE    = '#1a6fc4'
C_GREEN   = '#1a8a3a'
C_ORANGE  = '#c45c10'
C_PURPLE  = '#6b3cba'
C_RED     = '#c42020'
C_TEAL    = '#0e7d6e'

ACTION_COLORS = {
    'grasp':   C_BLUE,
    'move':    C_GREEN,
    'inspect': C_ORANGE,
    'open':    C_PURPLE,
    'place':   C_TEAL,
    'pour':    C_RED,
}
DEFAULT_COLOR = '#8b949e'


class GNNVisualizer:
    """
    Visualizador del entrenamiento GNN.
    Se engancha a GNNTrainer interceptando el loop.
    """

    def __init__(self, save_dir: str = "plots"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Métricas acumuladas
        self.train_losses : List[float] = []
        self.val_losses   : List[float] = []
        self.lr_history   : List[float] = []

        # Predicciones vs targets por acción (último epoch)
        self.pred_by_action   : Dict[str, List[float]] = {}
        self.target_by_action : Dict[str, List[float]] = {}

        # MAE por acción por época
        self.mae_by_action_epoch : Dict[str, List[float]] = {}

        self._current_preds   : List[float] = []
        self._current_targets : List[float] = []
        self._current_actions : List[str]   = []

    # ─────────────────────────────────────────────────────────
    # ENGANCHE AL TRAINER
    # ─────────────────────────────────────────────────────────

    def patch_trainer(self, trainer):
        """
        Intercepta train_supervised para capturar métricas.
        Llama esto ANTES de trainer.train_supervised(...).
        """
        viz = self
        original_train = trainer.train_supervised.__func__

        def patched_train(self_trainer, labeled_examples,
                          epochs=200, validation_split=0.2,
                          early_stopping_patience=20,
                          save_path="gnn_cost_optimizer.pth"):

            import torch
            import torch.nn as nn
            class WeightedHuberLoss(nn.Module):
                """Huber loss con pesos para penalizar errores en factores pequeños"""

                def __init__(self, delta=0.15):
                    super(WeightedHuberLoss, self).__init__()
                    self.delta = delta

                def forward(self, pred, target):
                    weights = 1.0 / (target + 0.1)
                    weights = weights / weights.mean()

                    diff = torch.abs(pred - target)
                    loss = torch.where(
                        diff < self.delta,
                        0.5 * diff ** 2,
                        self.delta * (diff - 0.5 * self.delta)
                    )

                    return (loss * weights).mean()

            # Setup igual que el original
            training_data = []
            for example in labeled_examples:
                te = self_trainer._convert_labeled_to_training(example)
                if te:
                    training_data.append(te)

            if not training_data:
                print("❌ Sin datos de entrenamiento"); return

            n_val      = int(len(training_data) * validation_split)
            np.random.shuffle(training_data)
            val_data   = training_data[:n_val]
            train_data = training_data[n_val:]

            print(f"Train: {len(train_data)} | Val: {len(val_data)}\n")

            sample_goals = [ex['goal'] for ex in
                            training_data[:min(10, len(training_data))]]
            self_trainer.gnn_optimizer.feature_extractor.fit_scalers(
                self_trainer.semantic_graph.graph,
                train_data[0]['perceptual_graph'],
                sample_goals
            )

            if self_trainer.gnn_optimizer.model is None:
                self_trainer.gnn_optimizer.initialize_model(
                    training_data[0]['semantic_graph'],
                    training_data[0]['perceptual_graph'],
                    training_data[0]['goal']
                )

            import torch.optim as optim
            import torch.nn.utils as nn_utils
            optimizer  = optim.AdamW(
                self_trainer.gnn_optimizer.model.parameters(),
                lr=0.001, weight_decay=0.01)
            criterion  = WeightedHuberLoss(delta=0.15)
            scheduler  = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=10)

            best_val  = float('inf')
            patience  = 0

            for epoch in range(epochs):
                self_trainer.gnn_optimizer.model.train()
                total_loss = 0; batch_count = 0

                viz._current_preds   = []
                viz._current_targets = []
                viz._current_actions = []

                np.random.shuffle(train_data)

                for example in train_data:
                    optimizer.zero_grad()
                    try:
                        data, goal_emb, _ = \
                            self_trainer.gnn_optimizer.prepare_graph_data(
                                example['semantic_graph'],
                                example['perceptual_graph'],
                                example['goal'])

                        target = torch.tensor(
                            example['optimal_factors'],
                            dtype=torch.float
                        ).to(self_trainer.gnn_optimizer.device)

                        pred   = self_trainer.gnn_optimizer.model(
                            data, goal_emb)
                        loss   = criterion(pred, target)
                        loss.backward()
                        nn_utils.clip_grad_norm_(
                            self_trainer.gnn_optimizer.model.parameters(),
                            max_norm=1.0)
                        optimizer.step()

                        total_loss  += loss.item()
                        batch_count += 1

                        # Capturar predicciones con acciones
                        p_np = pred.detach().cpu().numpy()
                        t_np = target.detach().cpu().numpy()
                        viz._current_preds.extend(p_np.tolist())
                        viz._current_targets.extend(t_np.tolist())

                        # Inferir acciones desde el grafo
                        for _, _, _, ed in example['semantic_graph'].edges(
                                keys=True, data=True):
                            viz._current_actions.append(
                                ed.get('action', 'unknown'))

                    except Exception as e:
                        continue

                avg_loss = (total_loss / batch_count
                            if batch_count > 0 else float('inf'))

                # Validación
                self_trainer.gnn_optimizer.model.eval()
                val_loss = 0; val_count = 0
                import torch
                with torch.no_grad():
                    for example in val_data:
                        try:
                            data, goal_emb, _ = \
                                self_trainer.gnn_optimizer.prepare_graph_data(
                                    example['semantic_graph'],
                                    example['perceptual_graph'],
                                    example['goal'])
                            target = torch.tensor(
                                example['optimal_factors'],
                                dtype=torch.float
                            ).to(self_trainer.gnn_optimizer.device)
                            pred = self_trainer.gnn_optimizer.model(
                                data, goal_emb)
                            val_loss   += criterion(pred, target).item()
                            val_count  += 1
                        except:
                            continue

                avg_val = (val_loss / val_count
                           if val_count > 0 else float('inf'))
                scheduler.step(avg_val)

                # Guardar métricas
                viz.train_losses.append(avg_loss)
                viz.val_losses.append(avg_val)
                viz.lr_history.append(
                    optimizer.param_groups[0]['lr'])
                viz._update_action_metrics()

                if (epoch + 1) % 5 == 0:
                    print(f"Epoch {epoch+1:3d}/{epochs} | "
                          f"Train: {avg_loss:.4f} | "
                          f"Val: {avg_val:.4f}")

                if avg_val < best_val:
                    best_val  = avg_val
                    patience  = 0
                    self_trainer.gnn_optimizer.is_trained = True
                    self_trainer.gnn_optimizer.save_model(save_path)
                else:
                    patience += 1

                if patience >= early_stopping_patience:
                    print(f"\n⚠ Early stopping en época {epoch+1}")
                    break

            print(f"\nMejor Val Loss: {best_val:.4f}")
            print(f"Modelo guardado en: {save_path}")

            # Generar plots automáticamente
            viz.save_all()

        trainer.train_supervised = types.MethodType(
            patched_train, trainer)
        print("✓ Visualizador enganchado al trainer")

    def _update_action_metrics(self):
        """Agrupa predicciones por acción y calcula MAE."""
        preds   = np.array(self._current_preds)
        targets = np.array(self._current_targets)
        actions = self._current_actions

        n = min(len(preds), len(actions))
        preds   = preds[:n]
        targets = targets[:n]
        actions = actions[:n]

        # Acumula pred/target por acción (solo último epoch para scatter)
        self.pred_by_action   = {}
        self.target_by_action = {}

        for p, t, a in zip(preds, targets, actions):
            self.pred_by_action.setdefault(a, []).append(float(p))
            self.target_by_action.setdefault(a, []).append(float(t))

        # MAE por acción
        for a in self.pred_by_action:
            p_arr = np.array(self.pred_by_action[a])
            t_arr = np.array(self.target_by_action[a])
            mae   = float(np.mean(np.abs(p_arr - t_arr)))
            self.mae_by_action_epoch.setdefault(a, []).append(mae)

    # ─────────────────────────────────────────────────────────
    # PLOTS
    # ─────────────────────────────────────────────────────────

    def _style_ax(self, ax):
        ax.set_facecolor(BG_CARD)
        ax.tick_params(colors=TEXT_SEC, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.grid(True, color=BG_CARD2, linewidth=0.5)
        ax.xaxis.label.set_color(TEXT_SEC)
        ax.yaxis.label.set_color(TEXT_SEC)
        ax.title.set_color(TEXT_PRI)

    def plot_loss_curves(self, ax=None):
        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(10, 5),
                                   facecolor=BG_DARK)
        self._style_ax(ax)

        ep = np.arange(1, len(self.train_losses) + 1)
        ax.plot(ep, self.train_losses, color=C_BLUE,
                lw=2, label='train loss')
        ax.plot(ep, self.val_losses,   color=C_GREEN,
                lw=1.5, ls='--', label='val loss')

        # Marcar cambios de lr
        prev_lr = self.lr_history[0] if self.lr_history else None
        for i, lr in enumerate(self.lr_history):
            if prev_lr and lr < prev_lr * 0.6:
                ax.axvline(i+1, color=C_ORANGE, lw=1,
                           ls=':', alpha=0.7)
            prev_lr = lr

        best_ep = int(np.argmin(self.val_losses)) + 1
        ax.axvline(best_ep, color=C_PURPLE, lw=1.2,
                   ls='--', alpha=0.8, label=f'mejor val (ép.{best_ep})')

        ax.set_xlabel('época')
        ax.set_ylabel('loss (log)')
        ax.set_title('Curvas de loss', fontweight='bold')
        ax.set_yscale('log')
        ax.legend(facecolor=BG_CARD2, edgecolor=BORDER,
                  labelcolor=TEXT_PRI, fontsize=9)

        if standalone:
            fig.tight_layout()
            path = os.path.join(self.save_dir, 'loss_curves.png')
            fig.savefig(path, dpi=150, bbox_inches='tight',
                        facecolor=BG_DARK)
            plt.close(fig)
            print(f"✓ {path}")

    def plot_pred_vs_target(self, ax=None):
        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(7, 7),
                                   facecolor=BG_DARK)
        self._style_ax(ax)

        for action, preds in self.pred_by_action.items():
            targets = self.target_by_action.get(action, [])
            n = min(len(preds), len(targets))
            color = ACTION_COLORS.get(action, DEFAULT_COLOR)
            ax.scatter(targets[:n], preds[:n], color=color,
                       alpha=0.65, s=28, label=action,
                       edgecolors='none')

        lim = [0, 2.0]
        ax.plot(lim, lim, '--', color=TEXT_SEC,
                lw=1, alpha=0.4, label='ideal')
        ax.set_xlim(0, 1.6); ax.set_ylim(0, 1.6)
        ax.set_xlabel('factor target')
        ax.set_ylabel('factor predicho')
        ax.set_title('Predicho vs target', fontweight='bold')
        ax.legend(facecolor=BG_CARD2, edgecolor=BORDER,
                  labelcolor=TEXT_PRI, fontsize=9)

        if standalone:
            fig.tight_layout()
            path = os.path.join(self.save_dir, 'pred_vs_target.png')
            fig.savefig(path, dpi=150, bbox_inches='tight',
                        facecolor=BG_DARK)
            plt.close(fig)
            print(f"✓ {path}")

    def plot_factor_distribution(self, ax=None):
        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(10, 5),
                                   facecolor=BG_DARK)
        self._style_ax(ax)

        actions = list(self.pred_by_action.keys())
        for i, action in enumerate(actions):
            color = ACTION_COLORS.get(action, DEFAULT_COLOR)
            data  = self.pred_by_action[action]
            ax.boxplot(data, positions=[i*2],
                       widths=0.7, patch_artist=True,
                       boxprops=dict(facecolor=color,
                                     alpha=0.35, color=color),
                       medianprops=dict(color='white', lw=2),
                       whiskerprops=dict(color=color, lw=1),
                       capprops=dict(color=color),
                       flierprops=dict(marker='o', color=color,
                                       alpha=0.4, markersize=4))

        ax.set_xticks(np.arange(len(actions)) * 2)
        ax.set_xticklabels(actions, color=TEXT_SEC)
        ax.axhline(1.0, color=TEXT_SEC, lw=0.8,
                   ls='--', alpha=0.4, label='factor neutro')
        ax.set_ylabel('factor predicho')
        ax.set_title('Distribución de factores por acción',
                     fontweight='bold')
        ax.legend(facecolor=BG_CARD2, edgecolor=BORDER,
                  labelcolor=TEXT_PRI, fontsize=9)

        if standalone:
            fig.tight_layout()
            path = os.path.join(self.save_dir,
                                'factor_distribution.png')
            fig.savefig(path, dpi=150, bbox_inches='tight',
                        facecolor=BG_DARK)
            plt.close(fig)
            print(f"✓ {path}")

    def plot_mae_by_action(self, ax=None):
        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(10, 5),
                                   facecolor=BG_DARK)
        self._style_ax(ax)

        ep = np.arange(1, len(self.train_losses) + 1)
        for action, maes in self.mae_by_action_epoch.items():
            color = ACTION_COLORS.get(action, DEFAULT_COLOR)
            n = min(len(maes), len(ep))
            ax.plot(ep[:n], maes[:n], color=color,
                    lw=1.5, label=action)

        ax.set_xlabel('época')
        ax.set_ylabel('MAE del factor')
        ax.set_title('Error por tipo de acción', fontweight='bold')
        ax.set_yscale('log')
        ax.legend(facecolor=BG_CARD2, edgecolor=BORDER,
                  labelcolor=TEXT_PRI, fontsize=9)

        if standalone:
            fig.tight_layout()
            path = os.path.join(self.save_dir, 'mae_by_action.png')
            fig.savefig(path, dpi=150, bbox_inches='tight',
                        facecolor=BG_DARK)
            plt.close(fig)
            print(f"✓ {path}")

    def save_all(self):
        """Genera el dashboard completo en un solo PNG."""
        if not self.train_losses:
            print("Sin métricas para graficar")
            return

        fig = plt.figure(figsize=(16, 10), facecolor=BG_DARK)
        gs  = gridspec.GridSpec(2, 2, figure=fig,
                                hspace=0.38, wspace=0.32)

        self.plot_loss_curves(ax=fig.add_subplot(gs[0, 0]))
        self.plot_pred_vs_target(ax=fig.add_subplot(gs[0, 1]))
        self.plot_factor_distribution(ax=fig.add_subplot(gs[1, 0]))
        self.plot_mae_by_action(ax=fig.add_subplot(gs[1, 1]))

        n_ep   = len(self.train_losses)
        best_v = min(self.val_losses) if self.val_losses else 0
        fig.suptitle(
            f'Entrenamiento GNN — NeoPath   '
            f'({n_ep} épocas · mejor val loss {best_v:.4f})',
            color=TEXT_PRI, fontsize=14, fontweight='bold', y=1.01
        )

        path = os.path.join(self.save_dir, 'gnn_training_dashboard.png')
        fig.savefig(path, dpi=150, bbox_inches='tight',
                    facecolor=BG_DARK)
        plt.close(fig)
        print(f"\n✓ Dashboard guardado en: {path}")


# ─────────────────────────────────────────────────────────────
# CÓMO USAR EN TU SCRIPT DE ENTRENAMIENTO
# ─────────────────────────────────────────────────────────────
#
# Agrega 3 líneas a tu main():
#
#   from gnn_visualizer import GNNVisualizer
#
#   viz = GNNVisualizer(save_dir="plots")
#   viz.patch_trainer(trainer)          # ← antes de train_supervised
#
#   trainer.train_supervised(
#       labeled_examples=training_data,
#       epochs=200,
#       ...
#   )
#   # viz.save_all() se llama automáticamente al terminar
#
# O para plots individuales después del entrenamiento:
#   viz.plot_loss_curves()
#   viz.plot_pred_vs_target()
#   viz.plot_factor_distribution()
#   viz.plot_mae_by_action()