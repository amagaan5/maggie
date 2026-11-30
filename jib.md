
import oci
from pathlib import Path
from langchain_oci import ChatOCIGenAI
from config import ENDPOINT, COMPARTMENT_ID, MODEL_ID
 
client = oci.generative_ai_inference.GenerativeAiInferenceClient(
    oci.config.from_file(),
    service_endpoint=ENDPOINT
)
 
llm = ChatOCIGenAI(
    model_id=MODEL_ID,
    service_endpoint=ENDPOINT,
    compartment_id=COMPARTMENT_ID,
    model_kwargs={
        "temperature": 0.0,
        "max_tokens": 4000
    }
)
 
 
 
cfg = '''

 
'''
 
question = '''
 
 

 
'''
 
old_code = '''
 

 
'''
 
tests = '''

 
'''
 
prompt = (
    "There is a multi file python question,so give python code only for the functions asked in the question.\n"
    "Use exact function name and parameters from tests.\n"
    "Add all imports.\n"
    "No comments, no explanations.\n\n"
    "question:\n" + question +
    "\n\nconfig.py:\n" + cfg +
    "\n\ntests.py:\n" + tests
)
 
if error.strip():
    prompt += "\n\nFix this error:\n" + error + "\n\nCurrent code:\n" + old_code
 
code = llm.invoke(prompt).content
# code = llm.invoke(prompt).content.replace("```python", "").replace("```", "")
# code = "\n".join(l for l in code.splitlines() if not l.strip().startswith("#")).strip()
 
Path("extra.txt").write_text(code + "\n", encoding="utf-8")
print("code saved in extra.txt")
