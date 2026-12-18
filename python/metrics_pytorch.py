import torch

from katago.train.metrics_pytorch import Metrics as KataGoMetrics


class Metrics(KataGoMetrics):
    @staticmethod
    @torch.no_grad()
    def get_model_norm_metrics(raw_model):
        groups = {}
        raw_model.add_reg_dict(groups)
        # The weight decay baseline uses half the squared norm, including attention.
        groups["normal"].extend(groups.pop("normal_attn", ()))
        device = groups["normal"][0].device
        norms = {}
        for name, tensors in groups.items():
            total = torch.zeros((), device=device, dtype=torch.float32)
            for tensor in tensors:
                total += torch.sum(tensor * tensor)
            norms[f"norm_{name}_batch"] = 0.5 * total
        return norms

    def metrics_dict_batchwise(
        self,
        raw_model,
        model_output_postprocessed_byheads,
        batch,
        soft_policy_weight_scale,
        value_loss_scale,
        td_value_loss_scales,
        main_loss_scale,
        intermediate_loss_scale,
        compute_model_norms=True,
    ):
        return self.metrics_for_heads(
            raw_model, model_output_postprocessed_byheads, batch, main_loss_scale, intermediate_loss_scale,
            soft_policy_weight_scale=soft_policy_weight_scale,
            value_loss_scale=value_loss_scale,
            td_value_loss_scales=td_value_loss_scales,
            compute_model_norms=compute_model_norms,
        )

    def metrics_dict_batchwise_single_heads_output(
        self,
        raw_model,
        model_output_postprocessed,
        batch,
        soft_policy_weight_scale,
        value_loss_scale,
        td_value_loss_scales,
        is_intermediate,
        compute_model_norms=True,
    ):
        (
            policy_logits,
            value_logits,
            td_value_logits,
            _,
            ownership_pretanh,
            pred_scoring,
            futurepos_pretanh,
            seki_logits,
            _,
            pred_scorestdev,
            _,
            pred_variance_time,
            pred_shortterm_value_error,
            _,
            scorebelief_logits,
        ) = model_output_postprocessed

        target_global_nc = batch["globalTargetsNC"]
        target_futurepos = batch["futurePosTargetsNCHW"]

        mask, mask_sum_hw, targets, target_weight_policy_player, target_weight_policy_opponent = self.policy_batch(batch)
        target_value, target_td_value = self.value_targets(target_global_nc)
        target_variance_time = target_global_nc[:, 22]
        global_weight = target_global_nc[:, 25]
        # Main-game rows have a recorded continuation. Side searches have no future boards or trajectory targets.
        target_weight_trajectory = target_global_nc[:, 33]
        target_weight_value = 1.0 - target_global_nc[:, 35]

        loss_policy_player, loss_policy_opponent, loss_policy_player_soft, loss_policy_opponent_soft = self.policy_losses(
            policy_logits, targets, target_weight_policy_player, target_weight_policy_opponent, global_weight,
        )

        loss_value, loss_td_value1, loss_td_value2, loss_td_value3 = self.value_losses(
            value_logits, td_value_logits, target_value, target_td_value,
            target_weight_value, target_weight_value, global_weight,
        )

        loss_futurepos = self.loss_futurepos_samplewise(
            futurepos_pretanh,
            target_futurepos,
            target_weight_trajectory,
            mask,
            mask_sum_hw,
            global_weight,
        ).sum()
        # Score spread is regularized against the predicted distribution on every row.
        loss_scorestdev = self.loss_scorestdev_samplewise(
            pred_scorestdev,
            scorebelief_logits,
            global_weight,
        ).sum()
        loss_variance_time = self.loss_variance_time_samplewise(
            pred_variance_time,
            target_variance_time,
            target_weight_trajectory,
            global_weight,
        ).sum()
        loss_shortterm_value_error = self.loss_shortterm_value_error_samplewise(
            pred_shortterm_value_error,
            td_value_logits,
            target_td_value,
            target_weight_trajectory,
            global_weight,
        ).sum()

        # The writer supplies no ownership, scoring or seki targets. Keep their
        # separate convolutions in autograd so DDP and weight decay see zero
        # gradients instead of unused parameters.
        unused_heads = 0.0 * (ownership_pretanh.sum() + pred_scoring.sum() + seki_logits.sum())
        loss_sum = torch.stack((
            loss_policy_player,
            loss_policy_opponent,
            loss_policy_player_soft * soft_policy_weight_scale,
            loss_policy_opponent_soft * soft_policy_weight_scale,
            loss_value * value_loss_scale,
            loss_td_value1 * td_value_loss_scales[0],
            loss_td_value2 * td_value_loss_scales[1],
            loss_td_value3 * td_value_loss_scales[2],
            loss_futurepos,
            loss_scorestdev,
            loss_variance_time,
            loss_shortterm_value_error,
            unused_heads,
        )).sum()

        results = {
            "p0loss_sum": loss_policy_player,
            "p1loss_sum": loss_policy_opponent,
            "p0softloss_sum": loss_policy_player_soft,
            "p1softloss_sum": loss_policy_opponent_soft,
            "vloss_sum": loss_value,
            "tdvloss1_sum": loss_td_value1,
            "tdvloss2_sum": loss_td_value2,
            "tdvloss3_sum": loss_td_value3,
            "fploss_sum": loss_futurepos,
            "sdregloss_sum": loss_scorestdev,
            "vtimeloss_sum": loss_variance_time,
            "evstloss_sum": loss_shortterm_value_error,
            "loss_sum": loss_sum,
            **self.prediction_metrics(policy_logits, value_logits, targets[0], target_weight_policy_player, global_weight),
        }

        if not is_intermediate:
            weight = global_weight.sum()
            results.update(self.policy_target_metrics(targets, target_weight_policy_player, global_weight, weight))
            if compute_model_norms:
                results.update(self.get_model_norm_metrics(raw_model))
        return results
