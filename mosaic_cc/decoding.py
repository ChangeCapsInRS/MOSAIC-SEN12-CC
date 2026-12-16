"""Beam-search caption generation and split-level evaluation."""

from typing import Callable, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .data import NO_CHANGE_CAPTIONS, CaptionDataset
from .metrics import get_eval_score

MAX_CAPTION_TOKENS = 52


@torch.no_grad()
def beam_search(encoder_out: torch.Tensor, decoder: nn.Module, word_map: Dict[str, int],
                beam_size: int) -> List[int]:
    """Generates one caption with beam search.

    Args:
        encoder_out: Decoder memory of one image pair, shape ``(S, 1, d)``.
        decoder: The caption decoder.
        word_map: Word map of the decoder.
        beam_size: Number of beams.

    Returns:
        The best token sequence, including ``<start>`` and, when reached, ``<end>``.
    """
    device = encoder_out.device
    vocab_size = len(word_map)
    k = beam_size

    tgt = torch.zeros(MAX_CAPTION_TOKENS, k).to(device).to(torch.int64)
    tgt_length = tgt.size(0)
    mask = (torch.triu(torch.ones(tgt_length, tgt_length)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, float(0.0)).to(device)

    tgt[0, :] = torch.LongTensor([word_map["<start>"]] * k).to(device)
    seqs = torch.LongTensor([[word_map["<start>"]]] * k).to(device)
    top_k_scores = torch.zeros(k, 1).to(device)
    complete_seqs: List[List[int]] = []
    complete_seqs_scores: List[torch.Tensor] = []
    step = 1

    k_prev_words = tgt.permute(1, 0)
    S = encoder_out.size(0)
    encoder_dim = encoder_out.size(-1)
    encoder_out = encoder_out.expand(S, k, encoder_dim).permute(1, 0, 2)

    while True:
        tgt = k_prev_words.permute(1, 0)
        tgt_embedding = decoder.position_encoding(decoder.vocab_embedding(tgt))
        memory = encoder_out.permute(1, 0, 2)
        pred = decoder.transformer(tgt_embedding, memory, tgt_mask=mask)
        pred = decoder.wdc(pred)
        scores = pred.permute(1, 0, 2)[:, step - 1, :].squeeze(1)
        scores = F.log_softmax(scores, dim=1)
        scores = top_k_scores.expand_as(scores) + scores
        if step == 1:
            top_k_scores, top_k_words = scores[0].topk(k, 0, True, True)
        else:
            top_k_scores, top_k_words = scores.view(-1).topk(k, 0, True, True)

        prev_word_inds = torch.div(top_k_words, vocab_size, rounding_mode="floor")
        next_word_inds = top_k_words % vocab_size
        seqs = torch.cat([seqs[prev_word_inds], next_word_inds.unsqueeze(1)], dim=1)

        incomplete_inds = [ind for ind, next_word in enumerate(next_word_inds) if next_word != word_map["<end>"]]
        complete_inds = list(set(range(len(next_word_inds))) - set(incomplete_inds))
        if len(complete_inds) > 0:
            complete_seqs.extend(seqs[complete_inds].tolist())
            complete_seqs_scores.extend(top_k_scores[complete_inds])

        k -= len(complete_inds)
        if k == 0:
            break
        seqs = seqs[incomplete_inds]
        encoder_out = encoder_out[prev_word_inds[incomplete_inds]]
        top_k_scores = top_k_scores[incomplete_inds].unsqueeze(1)
        k_prev_words = k_prev_words[incomplete_inds]
        k_prev_words[:, :step + 1] = seqs
        if step > 50:
            break
        step += 1

    if len(complete_seqs_scores) == 0:
        complete_seqs.extend(seqs.tolist())
        complete_seqs_scores.extend(top_k_scores.view(-1))
    best = complete_seqs_scores.index(max(complete_seqs_scores))
    return complete_seqs[best]


def decode_words(seq: List[int], rev_word_map: Dict[int, str]) -> str:
    """Joins the words of an id sequence with spaces and a trailing space."""
    return "".join(rev_word_map[t] + " " for t in seq)


@torch.no_grad()
def evaluate(encoder_image: nn.Module, encoder_feat: nn.Module, decoder: nn.Module, data_folder: str,
             prepared_folder: str, data_name: str, split: str, modality: str, word_map: Dict[str, int],
             beam_size: int = 5, device: Optional[torch.device] = None, reference_recoder: Optional[Callable] = None,
             max_images: Optional[int] = None, compute_metrics: bool = True, verbose: bool = True):
    """Captions every image pair of a split and scores the captions.

    Args:
        encoder_image: Image encoder.
        encoder_feat: Change encoder.
        decoder: Caption decoder.
        data_folder: Dataset folder with ``images/``.
        prepared_folder: Folder with the word map and split files.
        data_name: Base name of the split files.
        split: Split to evaluate.
        modality: Input modality of the model.
        word_map: Word map of the model.
        beam_size: Beam size.
        device: Device to run on; defaults to the device of ``decoder``.
        reference_recoder: Optional callable ``(image_name, encoded_captions) ->
            references`` that strips the special tokens of the dataset
            encoding and re-encodes the references into ``word_map``.
        max_images: Evaluate only the first ``max_images`` pairs.
        compute_metrics: Whether to compute the metrics.
        verbose: Whether to print progress and metrics.

    Returns:
        A dict with ``metrics``, ``change_metrics``, ``nochange_metrics``
        (empty when ``compute_metrics`` is false), ``change_acc``,
        ``nochange_acc`` and ``samples`` (one record per image pair).
    """
    device = device or next(decoder.parameters()).device
    for module in (encoder_image, encoder_feat, decoder):
        module.to(device).eval()

    rev_word_map = {v: k for k, v in word_map.items()}
    special = {word_map["<start>"], word_map["<end>"], word_map["<pad>"]}

    dataset = CaptionDataset(data_folder, prepared_folder, data_name, split, modality=modality)
    indices = list(range(dataset.cpi - 1, len(dataset), dataset.cpi))
    if max_images is not None:
        indices = indices[:max_images]
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0, pin_memory=False)

    references, hypotheses, samples = [], [], []
    change_hits = nochange_hits = n_change = n_nochange = 0
    for pos, (image_pairs, _, _, allcaps) in enumerate(
            tqdm(loader, desc=f"{split} beam={beam_size}", disable=not verbose)):
        image_name = dataset.image_names[indices[pos] // dataset.cpi]
        image_pairs = image_pairs.to(device)
        feat_a = encoder_image(image_pairs[:, 0])
        feat_b = encoder_image(image_pairs[:, 1])
        encoder_out = encoder_feat(feat_a, feat_b)
        seq = beam_search(encoder_out, decoder, word_map, beam_size)

        if reference_recoder is not None:
            img_captions = reference_recoder(image_name, allcaps[0].tolist())
        else:
            img_captions = [[w for w in c if w not in special] for c in allcaps[0].tolist()]
        hypothesis = [w for w in seq if w not in special]
        references.append(img_captions)
        hypotheses.append(hypothesis)

        ref_text = decode_words(img_captions[1], rev_word_map)
        hyp_text = decode_words(hypothesis, rev_word_map)
        is_change = ref_text not in NO_CHANGE_CAPTIONS
        if is_change:
            n_change += 1
            change_hits += hyp_text not in NO_CHANGE_CAPTIONS
        else:
            n_nochange += 1
            nochange_hits += hyp_text in NO_CHANGE_CAPTIONS

        record = {"index": indices[pos] // dataset.cpi, "image_name": image_name,
                  "category": image_name.split("_")[0], "is_change": is_change,
                  "hypothesis": hyp_text.strip()}
        record.update({f"ref_{j + 1}": decode_words(r, rev_word_map).strip() for j, r in enumerate(img_captions)})
        samples.append(record)

    result = {"metrics": {}, "change_metrics": {}, "nochange_metrics": {},
              "change_acc": change_hits / n_change if n_change else None,
              "nochange_acc": nochange_hits / n_nochange if n_nochange else None,
              "samples": samples, "references": references, "hypotheses": hypotheses}
    if compute_metrics:
        flags = [s["is_change"] for s in samples]
        if n_nochange:
            result["nochange_metrics"] = get_eval_score([r for r, c in zip(references, flags) if not c],
                                                        [h for h, c in zip(hypotheses, flags) if not c],
                                                        word_map, verbose)
        if n_change:
            result["change_metrics"] = get_eval_score([r for r, c in zip(references, flags) if c],
                                                      [h for h, c in zip(hypotheses, flags) if c],
                                                      word_map, verbose)
        result["metrics"] = get_eval_score(references, hypotheses, word_map, verbose)
    return result
