"""
templates.py — Prompt templates of the five strategies (Z0, F5, R5, Z1, N1) and output post-processing.

  Z0  zero-shot instruction
  F5  instruction + five fixed training examples
  R5  instruction + five training examples retrieved per story (EmbeddingGemma 2)
  Z1  instruction + ISO/IEC/IEEE 29148-inspired quality criteria (Clarity, Completeness, Atomicity)
  N1  QLoRA fine-tuning; uses the Z0 prompt for training and inference
"""

BASE_INSTR = ("Transform the following agile user story into one software system requirement. "
              "Output only the requirement, as a single sentence starting with \"The system shall\".")

# prompt-sensitivity paraphrases of the base instruction (used for Z0 / F5 only)
INSTR = {"base": BASE_INSTR,
         "p1": ("Rewrite the user story below as a single software system requirement. "
                "Respond with the requirement only: one sentence that begins with \"The system shall\"."),
         "p2": ("You are a requirements engineer. Convert this agile user story into exactly one system requirement. "
                "Give only that requirement, as one sentence starting with \"The system shall\".")}

# Z1 quality criteria -- each one can be removed for the ablation
CONSTRAINTS = {
    "clarity": "Clarity: use precise, unambiguous wording; avoid vague terms such as 'easily', 'efficiently' or 'user-friendly' unless you make them measurable.",
    "completeness": "Completeness: state the actor, the capability the system provides, the object it acts on, and any condition or constraint stated in the story.",
    "atomicity": "Atomicity: express exactly one testable requirement; do not combine several features in one sentence and do not add features that the story does not mention.",
}
Z1_VARIANTS = {
    "full": ["clarity", "completeness", "atomicity"],
    "no_clarity": ["completeness", "atomicity"],
    "no_completeness": ["clarity", "atomicity"],
    "no_atomicity": ["clarity", "completeness"],
}


def build_prompt(story, strategy, fewshot=None, z1_variant="full", instr="base"):
    I = INSTR[instr] if strategy in ("z0", "f5") else BASE_INSTR
    if strategy in ("z0", "qlora"):
        return f"{I}\n\nUser story: {story}\nRequirement:"
    if strategy in ("f5", "r5"):  # r5 = five examples retrieved per story with EmbeddingGemma 2
        ex = "\n\n".join(f"User story: {e['user_story']}\nRequirement: {e['system_requirement']}" for e in fewshot)
        return f"{I}\n\nExamples:\n\n{ex}\n\nUser story: {story}\nRequirement:"
    if strategy == "z1":
        rules = "\n".join(f"- {CONSTRAINTS[c]}" for c in Z1_VARIANTS[z1_variant])
        return f"{BASE_INSTR}\nThe requirement must satisfy these quality criteria:\n{rules}\n\nUser story: {story}\nRequirement:"
    raise ValueError(strategy)


def chat(tok, prompt, answer=None):
    # one user turn (Gemma has no system role); generation prompt appended for inference
    msgs = [{"role": "user", "content": prompt}]
    if "SmolLM3" in tok.name_or_path:
        # SmolLM3 reasons by default: "/no_think" switches extended thinking off. The training text is built as
        # inference prompt + answer, so the prompt is an exact prefix of the training sequence.
        msgs = [{"role": "system", "content": "/no_think"}] + msgs
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return p if answer is None else p + answer + "<|im_end|>\n"
    if "granite" in tok.name_or_path.lower():
        # Granite's default system prompt contains today's date; a fixed system text keeps every run identical.
        msgs = [{"role": "system", "content": "You are Granite, developed by IBM. You are a helpful AI assistant."}] + msgs
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return p if answer is None else p + answer + tok.eos_token
    if answer is None:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False)


def postprocess(text):
    t = text.replace("<think>", " ").replace("</think>", " ").strip().strip('"').replace("\n", " ")
    i = t.find("The system shall")
    if i > 0:
        t = t[i:]
    for stop in ["User story:", "Requirement:", "Note:", "Explanation:"]:
        j = t.find(stop, 1)
        if j > 0:
            t = t[:j]
    return " ".join(t.split())
