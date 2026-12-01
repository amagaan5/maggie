import oci
from pathlib import Path
from langchain_oci import ChatOCIGenAI
from config import ENDPOINT, COMPARTMENT_ID, MODEL_ID
 
 
 
with open("config.py", "r") as f:
    config =  f.read()

with open("q.txt", "r") as f:
    question =  f.read()

 
with open("../pytest/tests.py", "r") as f:
    test =  f.read()
 
# with open("../error.txt", "r") as f:
#     error =  f.read()
 
# with open("agents.py", "r") as f:
#     code =  f.read()
 
 
#question = """ """
 
 
 
 
prompt = f"""
Write the complete given function implementation that passes all tests below.
 
This is the given question :
{question}
 
Use config.py as the configuration.
Follow the pytest assertions exactly.
Return only Python code.
 
CONFIG:
{config}
 
TESTS:
{test}
 
 
Here is the current code : {code}
 
Fix those errors
Here are the errors : {error}

"""
 
 
llm = ChatOCIGenAI(
    model_id=MODEL_ID,
    service_endpoint=ENDPOINT,
    compartment_id=COMPARTMENT_ID,
    model_kwargs={
        "temperature": 0.0,
        "max_tokens": 4000
    }
)
  
response = llm.invoke(prompt)
answer = response.content.strip()
 
with open("ans.txt", "w") as f:
    f.write(answer)
 
print(response.usage_metadata)
print("done")

#-------------------------------------------------------------------
#./run.sh > ../errors.txt 2>&1
