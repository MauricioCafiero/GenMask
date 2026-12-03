"""
A custom Hugging Face pipeline ("molecule-mask-fill") for the GenMask
generative mask-filling model, cafierom/bert-base-cased-ChemTok-ZN250K-V1.

This file is self-contained: it can be uploaded to the model repository (declared
in the repo's config.json under custom_pipelines) so that anyone can instantiate
the pipeline directly from the Hub, without cloning the GenMaskFill repository:

    from transformers import pipeline

    filler = pipeline("molecule-mask-fill",
                      model="cafierom/bert-base-cased-ChemTok-ZN250K-V1",
                      trust_remote_code=True)

    # a single molecule -> a variable number of new molecules
    results = filler("CC(=O)Oc1ccccc1C(=O)O", percent=0.10)
    for r in results:
        print(r["new_smiles"], r["qed"])

    # a list of molecules -> one list of results per molecule
    results = filler(["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1"], percent=0.15)

Requires: transformers, torch, numpy and rdkit (pip install rdkit), since the
generated molecules are validated and QED-scored locally.
"""
import random

import numpy as np
from transformers import FillMaskPipeline, Pipeline

try:
    from rdkit import Chem
    from rdkit.Chem import QED
except ImportError as err:
    raise ImportError(
        "The molecule-mask-fill pipeline requires rdkit (pip install rdkit) "
        "to validate generated molecules and calculate QED values."
    ) from err


class MoleculeMaskFillPipeline(Pipeline):
    '''
    A Hugging Face pipeline for generating analogue molecules from a SMILES
    string. Input: a SMILES string (or a list of them) and a call-time
    `percent`. Output: a list of dicts (one per generated molecule, a variable
    number) with keys input_smiles, new_smiles, entropy and qed.
    '''

    def _sanitize_parameters(self, percent = 0.10, **kwargs):
      '''
      Extracts the call-time parameter: percent = the fraction of tokens to
      mask per generation pass. Unknown kwargs are accepted and left unused so
      stray keyword arguments never crash a run.
      '''
      forward_params = {"percent": percent}
      return {}, forward_params, {}

    def preprocess(self, smiles):
      '''
      Accepts a single SMILES string and passes it through to _forward.
      '''
      if not isinstance(smiles, str):
        raise ValueError(f"Expected a SMILES string, got {type(smiles).__name__}: {smiles!r}")
      return {"smiles": smiles}

    def _mask_and_fill(self, text, print_flag, mask_flag, percent, top_k):
      '''
      One generation pass: mask the requested percentage of the molecule's
      tokens (from the start, from the end or randomly), send the masked
      string to the mask filler, and unmask the masked positions
      most-confident-first (highest top-1 probability first), expanding into
      all possible new strings where the top k beams at each position are kept
      if their probability is greater than 0.1. Entropy is accumulated for each
      beam along the way.

        Args:
            text: The SMILES string of the original molecule.
            print_flag: unused here, kept for API parity with CafChemSubs.gen_from_multimask.
            mask_flag: "first" (mask from the start), "last" (mask from the end) or "random".
            percent: the fraction of tokens to mask.
            top_k: the number of candidate beams to expand at each masked position.

        Returns:
            smiles: a list of all the generated SMILES (valid or not at this stage).
            entropies: the entropy of each generated SMILES.
      '''
      tok = self.tokenizer
      filler = self._mask_filler

      new_tok_list = []
      single_tok = tok(text, padding = True, truncation = True, max_length=250, return_special_tokens_mask=True)
      length_count = 0
      for token in single_tok["input_ids"]:
        if token != 0:
          length_count += 1

      if mask_flag == "last":
        masked_tokens = [*range(int(length_count*(1.0-percent))-1,length_count-1)]
      elif mask_flag == "first":
        masked_tokens = [*range(0,int(length_count*percent))]
      elif mask_flag == "random":
        masked_tokens = random.sample(range(1, length_count), int(length_count*percent))

      for j,token in enumerate(single_tok["input_ids"]):
        if token != 0:
          if j in masked_tokens:
            new_tok_list.append(103)
          else:
            new_tok_list.append(token)
      masked_smile = tok.decode(new_tok_list,
                    skip_special_tokens=False).replace("[PAD]","").replace("[SEP]","").replace("[CLS]","").replace(" ","")
      result = filler(masked_smile,top_k=top_k)

      # The filler reports one sublist per [MASK] occurrence, in left-to-right order, except when
      # there is exactly one mask, where it returns a single flat list instead. Track the position
      # of each mask within the token list so a candidate can be dropped into the right slot.
      pieces = tok.convert_ids_to_tokens(new_tok_list)
      mask_slots = [idx for idx,tok_id in enumerate(new_tok_list) if tok_id == 103]
      if len(mask_slots) == 1:
        result = [result]

      # Most-likely-first: rank mask slots by their top-1 confidence, highest first.
      top1_scores = [result[i][0]["score"] for i in range(len(result))]
      fill_order = sorted(range(len(result)), key=lambda i: top1_scores[i], reverse=True)

      beams = [{"pieces": pieces, "entropy": 0.0}]
      for mask_i in fill_order:
        new_beams = []
        slot = mask_slots[mask_i]
        for beam in beams:
          for j in range(top_k):
            p = result[mask_i][j]["score"]
            if p > 0.1:
              new_pieces = beam["pieces"].copy()
              new_pieces[slot] = result[mask_i][j]["token_str"]
              new_beams.append({"pieces": new_pieces, "entropy": beam["entropy"] - p*np.log(p)})
        beams = new_beams

      special_strs = {tok.cls_token, tok.sep_token, tok.pad_token}
      smiles = []
      entropies = []
      for beam in beams:
        new_smile = "".join(p for p in beam["pieces"] if p not in special_strs).replace("##","")
        smiles.append(new_smile)
        entropies.append(beam["entropy"])

      return smiles, entropies

    def _validate_smiles(self, in_smiles, in_entropy):
      '''
      Drops SMILES that do not compile to valid MOL objects, converts the rest
      to canonical SMILES and removes duplicates.

        Returns:
            unique_smiles: a list of the unique, valid generated molecules.
            unique_entropies: the entropy of each generated molecule.
      '''
      valid_smiles = []
      valid_entropies = []
      for smile,entropy in zip(in_smiles,in_entropy):
        if Chem.MolFromSmiles(smile) is not None:
          valid_smiles.append(smile)
          valid_entropies.append(entropy)

      canon_smiles = [Chem.CanonSmiles(smile) for smile in valid_smiles]
      unique_smiles = []
      unique_entropies = []
      for smile,entropy in zip(canon_smiles,valid_entropies):
        if smile not in unique_smiles:
          unique_smiles.append(smile)
          unique_entropies.append(entropy)

      return unique_smiles,unique_entropies

    def _forward(self, inputs, percent = 0.10):
      '''
      Runs the full generation routine on the input SMILES: one pass masking
      from the start, one masking from the end and four random masking passes,
      deduplicating across passes; the results are then validated, deduplicated
      again in canonical form and QED-scored. This mirrors
      cafierom/GenMaskFill's CafChemSubs.gen_mask on un-modified shared logic.
      Invalid input SMILES yield an empty result, as in CafChemSubs.
      '''
      if getattr(self, "_mask_filler", None) is None:
        self._mask_filler = FillMaskPipeline(model = self.model, tokenizer = self.tokenizer,
                                             task = "molecule-mask-fill", device = self.device)

      smile = inputs["smiles"]
      try:
        main_smiles = []
        main_entropy = []

        passes = ["first", "last", "random", "random", "random", "random"]
        for mask_flag in passes:
          result, calc_entropy = self._mask_and_fill(smile, print_flag = False,
                                                     mask_flag = mask_flag, percent = percent, top_k = 3)
          for new_smile, entropy in zip(result, calc_entropy):
            if new_smile not in main_smiles:
              main_smiles.append(new_smile)
              main_entropy.append(entropy)

        final_smiles, final_entropy = self._validate_smiles(main_smiles, main_entropy)
        qeds = [QED.default(Chem.MolFromSmiles(smile)) for smile in final_smiles]
      except Exception:
        final_smiles = []
        final_entropy = []
        qeds = []

      return {"input_smiles": smile,
              "new_smiles": final_smiles,
              "entropy": final_entropy,
              "qed": qeds}

    def postprocess(self, outputs):
      '''
      Flattens the forward result into one dict per generated molecule; the
      number of dicts varies from run to run (and can be zero if nothing valid
      was generated).
      '''
      return [{"input_smiles": outputs["input_smiles"],
               "new_smiles": new_smile,
               "entropy": entropy,
               "qed": qed}
              for new_smile, entropy, qed in zip(outputs["new_smiles"],
                                                 outputs["entropy"],
                                                 outputs["qed"])]
