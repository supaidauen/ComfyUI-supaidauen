import re
from datetime import datetime as dt
import itertools

class supaidauen_PromptConsolidator:
  @ classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {},
      "optional": {
        "positve_g": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "positve_l": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "negative": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "option_replace":  ("STRING", {"multiline": False, "default": "", "forceInput": True}),
        "replace": ("STRING", {"multiline": True, "default": ""}),
        "split": ("STRING", {"multiline": False, "default": ";", "forceInput": False}),
      },
    }
  #
  RETURN_TYPES = ("STRING", "STRING", "STRING", )
  RETURN_NAMES = ("positive_g", "positive_l", "negative", )
  FUNCTION = "doit"
  CATEGORY = "supaidauen/Util"
  #
  def doit(self, positve_g="", positve_l="", negative="", option_replace='', replace='',split=';' ):
    r_w_o = option_replace.split(split)
    r_o = replace.split(split)
    combined_replace = list(itertools.zip_longest(r_w_o, r_o, fillvalue=''))
    for r_w,t_w in combined_replace:
      if r_w == "" or t_w == "":
        pass
      else:
        positve_g = positve_g.replace(t_w,r_w)
        positve_l = positve_l.replace(t_w,r_w)
        negative = negative.replace(t_w,r_w)
    return (positve_g,positve_l,negative)

class supaidauen_TextConcatenate:
  @ classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {},
        "optional": {
        "text1": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "text2": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "separator": ("STRING", {"multiline": False, "default": ""}),
      },
    }
  #
  RETURN_TYPES = ("STRING", )
  RETURN_NAMES = ("STRING", )
  FUNCTION = "doit"
  CATEGORY = "supaidauen/Util"
  #
  def doit(self, text1="", text2="", separator=""):
      return (f"{text1}{separator}{text2}", )

class supaidauen_TextReplace:
  @ classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {},
        "optional": {
        "text": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "replace_with": ("STRING", {"multiline": True, "default": "", "forceInput": True}),
        "replace": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "split": ("STRING", {"multiline": False, "default": ";", "forceInput": False}),
      },
    }
  #
  RETURN_TYPES = ("STRING", )
  RETURN_NAMES = ("text", )
  FUNCTION = "doit"
  CATEGORY = "supaidauen/Util"
  #
  def doit(self, text="", replace_with="", replace="",split=';'):
      r_w_o = replace_with.split(split)
      r_o = replace.split(split)
      combined_replace = list(itertools.zip_longest(r_w_o, r_o, fillvalue=''))
      for r_w,t_w in combined_replace:
        if r_w == "" or t_w == "":
          pass
        else:
          text  = text.replace(t_w,r_w)
      text_return = text
      return (f"{text_return}", )

class supaidauen_TextWildcard:
  @ classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {
        "wildcard": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
      },
        "optional": {
          "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff})},
        "hidden": {
          "unique_id": "UNIQUE_ID",
        },
    }
  #
  RETURN_TYPES = ("STRING", )
  RETURN_NAMES = ("text", )
  FUNCTION = "doit"
  CATEGORY = "supaidauen/Util"
  #
  def doit(self, wildcard="", seed=0, unique_id=0):
    if seed is not None:
      seed = seed + int(unique_id)
      random.seed(seed)

    pattern = re.compile(r"\{([^{}]+)\}")

    def pick_choice(match):
      choices = match.group(1).split("|")
      return random.choice(choices)

    text = pattern.sub(pick_choice, wildcard)
    return (f"{text}", )

class supaidauen_Text_w_Options_Replace_LoRA:
  @ classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {},
        "optional": {
        "option_add":  ("STRING", {"multiline": False, "default": "", "forceInput": True}),
        "option_replace":  ("STRING", {"multiline": False, "default": "", "forceInput": True}),
        "wildcard": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "lora_15": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "lora_XL": ("STRING", {"multiline": True, "default": "", "forceInput": False}),
        "replace": ("STRING", {"multiline": False, "default": ""}),
        "split": ("STRING", {"multiline": False, "default": ";", "forceInput": False}),
      },
    }
  #
  RETURN_TYPES = ("STRING", "STRING", "STRING" )
  RETURN_NAMES = ("wildcard_15", "wildcard_XL", "wildcard")
  FUNCTION = "doit"
  CATEGORY = "supaidauen/Util"

  def doit(self, option_add='', option_replace='', wildcard='', lora_15='', lora_XL='', replace='',split=';'):
    BREAK = "\nBREAK\n"
    option_replace = option_replace.split(split)
    replace = replace.split(split)
    combined_replace = list(itertools.zip_longest(option_replace, replace, fillvalue=''))
    for replace_with,to_replace in combined_replace:
      if replace_with == "" or to_replace == "":
        pass
      else:
        wildcard = wildcard.replace(to_replace,replace_with)
    wildcard = wildcard+BREAK+option_add
    wildcard_15 = wildcard+BREAK+lora_15.replace(",","")
    wildcard_XL = wildcard+BREAK+lora_XL.replace(",","")
    return (wildcard_15, wildcard_XL, wildcard )

class supaidauen_TextConcatenateFileName:
  @ classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {},
      "optional": {
        "moniker": ("STRING", {"multiline": False, "default": "", "forceInput": True}),
        "seed": ("INT", {"default": 0, "forceInput": True}),
        "sd15": ("STRING", {"multiline": False, "default": "", "forceInput": True}),
        "sdXL": ("STRING", {"multiline": False, "default": "", "forceInput": True}),
        "PNY": ("STRING", {"multiline": False, "default": "", "forceInput": True}),
        "pose": ("STRING", {"multiline": False, "default": "", "forceInput": True}),
        "separator": ("STRING", {"multiline": False, "default": "-"}),
      },
    }
  #
  RETURN_TYPES = ("STRING", )
  RETURN_NAMES = ("STRING", )
  FUNCTION = "doit"
  CATEGORY = "supaidauen/Util"
  #
  def doit(self, moniker="",PNY="",sd15="",sdXL="",pose="",separator="",seed=0):
    sd15 = sd15.replace(".safetensors","").replace(".pt","")
    if "\\" in sd15:
      sd15 = sd15.split("\\")[1]
    sdXL = sdXL.replace(".safetensors","").replace(".pt","")
    if "\\" in sdXL:
      sdXL = sdXL.split("\\")[1]
    PNY = PNY.replace(".safetensors","").replace(".pt","")
    if "\\" in PNY:
      PNY = PNY.split("\\")[1]
    padded_seed = f"{seed:016}"
    pose = pose.split("\\")[-1].split(".")[0]
    return (f"{moniker}{separator}{padded_seed}{separator}{PNY}{separator}{sd15}{separator}{sdXL}{separator}{pose}", )

class supaidauen_RunIDConcatenate:
  @ classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {
        "string" : ("STRING", {"multiline": False, "default": "", "forceInput": True}),
        "separator" : ("STRING", {"multiline": False, "default": "", "forceInput": False}),
      },
      "optional": {},
    }
  #
  RETURN_TYPES = ("STRING", )
  RETURN_NAMES = ("string", )
  FUNCTION = "doit"
  CATEGORY = "supaidauen/Util"
  #
  #
  #
  @classmethod
  def IS_CHANGED(self, string, separator):
    return float('nan')
  #
  def doit(self, string='',separator=''):
    runid = dt.today().strftime('%Y%m%d%H%M%S')
    string = string+separator+runid
    return (string, )

class supaidauen_KREA_Masker:
  @ classmethod
  def INPUT_TYPES(cls):
    return {
      "required": {
        "value01": ("FLOAT", {"default": 1.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value02": ("FLOAT", {"default": 1.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value03": ("FLOAT", {"default": 1.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value04": ("FLOAT", {"default": 1.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value05": ("FLOAT", {"default": 1.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value06": ("FLOAT", {"default": 1.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value07": ("FLOAT", {"default": 1.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value08": ("FLOAT", {"default": 1.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value09": ("FLOAT", {"default": 2.5, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value10": ("FLOAT", {"default": 5.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value11": ("FLOAT", {"default": 1.1, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "value12": ("FLOAT", {"default": 4.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
        "multiplier": ("FLOAT", {"default": 1.0, "min": -10000.0, "max": 10000.0, "step": 0.05 }),
      },
      "optional": {},
    }
  RETURN_TYPES = ("STRING","FLOAT", )
  RETURN_NAMES = ("rebalance","multiplier", )
  FUNCTION = "doit"
  CATEGORY = "supaidauen/Util"
  def doit(self, value01,
            value02,
            value03,
            value04,
            value05,
            value06,
            value07,
            value08,
            value09,
            value10,
            value11,
            value12,
            multiplier,):
    rebalance = f"{value01},{value02},{value03},{value04},{value05},{value06},{value07},{value08},{value09},{value10},{value11},{value12}"
    return (rebalance,multiplier )

class I2VAtoRef2VA:
  @classmethod
  def INPUT_TYPES(cls):
    return {
        "required": {
            "i2va_prompt": ("STRING", {"multiline": True, "default": ""}),
            "subject_name": ("STRING", {"default": "C4rla"}),
            "picture_tag": ("STRING", {"default": "<Picture 1>"}),
            "anchor_first_frame": ("BOOLEAN", {"default": True}),
        }
    }

  RETURN_TYPES = ("STRING",)
  RETURN_NAMES = ("ref2va_prompt",)
  FUNCTION = "convert"
  CATEGORY = "MiniMax/Prompting"

  def convert(self, i2va_prompt, subject_name, picture_tag, anchor_first_frame):
    # 1. Extract the 3 base sections using regex
    desc_match = re.search(
      r"integrated_multimodal_description:\s*(.*?)(?=\n\s*overall_soundscape:|\Z)",
      i2va_prompt,
      re.DOTALL | re.IGNORECASE,
    )
    sound_match = re.search(
      r"overall_soundscape:\s*(.*?)(?=\n\s*non_diegetic_music:|\Z)",
      i2va_prompt,
      re.DOTALL | re.IGNORECASE,
    )
    music_match = re.search(
      r"non_diegetic_music:\s*(.*)",
      i2va_prompt,
      re.DOTALL | re.IGNORECASE,
    )

    raw_desc = desc_match.group(1).strip() if desc_match else i2va_prompt.strip()
    soundscape = sound_match.group(1).strip() if sound_match else "Natural ambient audio."
    music = music_match.group(1).strip() if music_match else "N/A"

    # 2. Separate the character intro sentence from the action sentences
    # Assumes the first sentence introduces the subject (e.g., "[Shot 1] C4rla, <Picture 1>, a pale 13-year-old...")
    clean_desc = re.sub(r"^\[Shot\s*\d+\]\s*", "", raw_desc, flags=re.IGNORECASE)
    sentences = re.split(r"(?<=[.!?])\s+", clean_desc, maxsplit=1)
    
    intro_sentence = sentences[0]
    action_body = sentences[1] if len(sentences) > 1 else ""

    # Clean up tags inside the subject definition so it reads naturally
    subj_desc = intro_sentence.replace(picture_tag, "").replace(" ,", ",").strip(" .")
    subj_desc = re.sub(r"\s{2,}", " ", subj_desc)

    # Replace subject name with <Subject 1> in the action body
    if subject_name:
      action_body = re.sub(
        rf"\b{re.escape(subject_name)}\b", "<Subject 1>", action_body
      )

    # 3. Build the 6 Ref2VA sections
    subject_definitions = f"<Subject 1>: {subj_desc}, sourced from {picture_tag}."

    summary = (
      f"In a single continuous shot, <Subject 1> performs the described actions "
      f"while maintaining the composition and appearance established in {picture_tag}."
    )

    retention_analysis = (
      f"From {picture_tag}, retain the exact appearance, clothing, proportions, "
      f"and hairstyle of <Subject 1>, along with the background environment, lighting, "
      f"and camera framing."
    )

    anchor_line = (
      f"The shot begins from {picture_tag} in a continuous shot, maintaining the "
      f"initial composition, lighting, and exact appearance of <Subject 1> without "
      f"cuts or camera angle changes. "
      if anchor_first_frame
      else ""
    )

    detailed_description = f"[Shot 1] {anchor_line}{action_body}".strip()

    ref2va_output = (
      f"subject_definitions:\n{subject_definitions}\n\n"
      f"summary:\n{summary}\n\n"
      f"retention_analysis:\n{retention_analysis}\n\n"
      f"detailed_description:\n{detailed_description}\n\n"
      f"overall_soundscape:\n{soundscape}\n\n"
      f"non_diegetic_music:\n{music}"
    )

    return (ref2va_output,)


class supaidauen_SplitTextToList:
    """Split a multiline or single-line string on a delimiter into a list."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": ""}),
                "delimiter": ("STRING", {"multiline": False, "default": ","}),
            },
            "optional": {
                "strip_whitespace": ("BOOLEAN", {"default": True}),
                "remove_empty": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("list",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "split"
    CATEGORY = "text/processing"

    def split(self, text, delimiter, strip_whitespace=True, remove_empty=True):
        # Handle escape sequences typed into the delimiter box, e.g. "\n"
        delimiter = delimiter.encode("utf-8").decode("unicode_escape")

        if delimiter == "":
            raise ValueError("Delimiter cannot be empty.")

        parts = text.split(delimiter)

        if strip_whitespace:
            parts = [p.strip() for p in parts]
        if remove_empty:
            parts = [p for p in parts if p != ""]

        return (parts,)
