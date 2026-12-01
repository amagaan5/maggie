====================================  knowledge.py  ============================

import math

from config import (
    ENDPOINT,
    COMPARTMENT_ID,
    MODEL_ID,
    EMBED_MODEL_ID,
    SOURCE,
    TOP_K,
    MIN_SCORE,
)


def _make_client():
    import oci

    return oci.generative_ai_inference.GenerativeAiInferenceClient(
        oci.config.from_file(),
        service_endpoint=ENDPOINT,
        retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY,
        timeout=(10, 120),
    )


def make_llm(temperature=0.0, max_tokens=200):
    from langchain_oci import ChatOCIGenAI

    client = _make_client()

    return ChatOCIGenAI(
        model_id=MODEL_ID,
        service_endpoint=ENDPOINT,
        compartment_id=COMPARTMENT_ID,
        client=client,
        model_kwargs={
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )


def make_embedder():
    from langchain_oci import OCIGenAIEmbeddings

    client = _make_client()

    return OCIGenAIEmbeddings(
        model_id=EMBED_MODEL_ID,
        service_endpoint=ENDPOINT,
        compartment_id=COMPARTMENT_ID,
        client=client,
    )


def chunk_policy(text, source=SOURCE):
    chunks = []

    for block in text.split("\n\n"):
        cleaned = " ".join(
            line.strip()
            for line in block.splitlines()
            if line.strip()
        )

        if not cleaned:
            continue

        topic = cleaned.split(":", 1)[0].strip()

        chunks.append(
            {
                "chunk_id": f"pol-{len(chunks) + 1:02d}",
                "text": cleaned,
                "metadata": {
                    "source": source,
                    "topic": topic,
                },
            }
        )

    return chunks


def cosine(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))

    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))

    if length_a == 0 or length_b == 0:
        return 0.0

    return dot_product / (length_a * length_b)


def build_index(chunks, embedder):
    texts = [chunk["text"] for chunk in chunks]

    # The tests require exactly one embed_documents call.
    vectors = embedder.embed_documents(texts)

    return [
        {
            **chunk,
            "vector": vector,
        }
        for chunk, vector in zip(chunks, vectors)
    ]


def retrieve(
    index,
    question,
    embedder,
    k=TOP_K,
    min_score=MIN_SCORE,
):
    query_vector = embedder.embed_query(question)
    hits = []

    for record in index:
        score = round(
            cosine(record["vector"], query_vector),
            4,
        )

        if score >= min_score:
            hits.append(
                {
                    "chunk_id": record["chunk_id"],
                    "text": record["text"],
                    "score": score,
                }
            )

    hits.sort(
        key=lambda hit: hit["score"],
        reverse=True,
    )

    return hits[:k]

============================================== tools.py ============================================
import copy
import re

from config import (
    EMPLOYEES,
    LEAVE_TYPES,
    MAX_CASUAL_AT_ONCE,
    FIRST_LEAVE_ID,
)


def parse_request(text):
    employee_match = re.search(r"\bE\d{3}\b", text)
    employee_id = (
        employee_match.group(0)
        if employee_match
        else None
    )

    lower_text = text.lower()

    leave_type = None

    for value in LEAVE_TYPES:
        if re.search(rf"\b{re.escape(value.lower())}\b", lower_text):
            leave_type = value.lower()
            break

    days_match = re.search(
        r"\b(\d+)\s+days?\b",
        lower_text,
    )
    days = int(days_match.group(1)) if days_match else None

    if "apply" in lower_text:
        intent = "apply"
    elif "balance" in lower_text:
        intent = "balance"
    else:
        intent = "policy"

    question = re.sub(
        r"^E\d{3}\s*:\s*",
        "",
        text,
    ).strip()

    return {
        "employee_id": employee_id,
        "intent": intent,
        "leave_type": leave_type,
        "days": days,
        "question": question,
    }


def missing_fields(request):
    required = ["employee_id"]

    if request["intent"] == "balance":
        required.append("leave_type")

    elif request["intent"] == "apply":
        required.extend(["leave_type", "days"])

    return [
        field
        for field in required
        if request.get(field) is None
    ]


class LeaveDesk:
    def __init__(self, employees=None):
        self.employees = copy.deepcopy(
            EMPLOYEES if employees is None else employees
        )
        self.leaves = []
        self.next_leave_id = FIRST_LEAVE_ID

    def _validate_employee(self, employee_id):
        if employee_id not in self.employees:
            raise ValueError(
                f"Unknown employee: {employee_id}"
            )

    def _validate_leave_type(self, leave_type):
        if leave_type not in LEAVE_TYPES:
            raise ValueError(
                f"Unknown leave type: {leave_type}"
            )

    def check_balance(self, employee_id, leave_type):
        self._validate_employee(employee_id)
        self._validate_leave_type(leave_type)

        employee = self.employees[employee_id]

        return {
            "employee_id": employee_id,
            "leave_type": leave_type,
            "balance": employee["balance"][leave_type],
        }

    def apply_leave(self, employee_id, leave_type, days):
        self._validate_employee(employee_id)
        self._validate_leave_type(leave_type)

        if days < 1:
            raise ValueError("Days must be at least 1")

        if (
            leave_type == "casual"
            and days > MAX_CASUAL_AT_ONCE
        ):
            raise ValueError(
                "Casual leave is limited to "
                f"{MAX_CASUAL_AT_ONCE} days at a time"
            )

        employee = self.employees[employee_id]
        balance = employee["balance"][leave_type]

        if days > balance:
            return {
                "status": "rejected",
                "reason": "insufficient balance",
                "employee_id": employee_id,
                "leave_type": leave_type,
                "requested": days,
                "balance": balance,
            }

        employee["balance"][leave_type] -= days

        leave = {
            "status": "approved",
            "leave_id": f"LV-{self.next_leave_id}",
            "employee_id": employee_id,
            "name": employee["name"],
            "leave_type": leave_type,
            "days": days,
            "balance_left": employee["balance"][leave_type],
        }

        self.next_leave_id += 1
        self.leaves.append(leave)

        return leave


def make_tools(desk):
    return {
        "check_balance": desk.check_balance,
        "apply_leave": desk.apply_leave,
    }


def run_tool(tools, name, args):
    if name not in tools:
        return {
            "ok": False,
            "error": f"unknown tool: {name}",
        }

    try:
        result = tools[name](**args)

        return {
            "ok": True,
            "result": result,
        }

    except (ValueError, TypeError) as error:
        return {
            "ok": False,
            "error": str(error),
        }

=============================================== main.py =======================================
import sys

import config
import knowledge

from tools import LeaveDesk
from agents import (
    Coordinator,
    PolicyAgent,
    ActionAgent,
    summarize,
)


def print_result(result):
    print()
    print(f"Request: {result['request']}")
    print(f"[{result['agent']}] {result['status']}")
    print(f"Answer: {result['answer']}")


def check_oci():
    llm = knowledge.make_llm()

    response = llm.invoke(
        "Reply with exactly: OCI Generative AI is working."
    )

    print(response.content.strip())

    embedder = knowledge.make_embedder()
    vector = embedder.embed_query("hello")

    print("Embedding size:", len(vector))


def build_coordinator():
    embedder = knowledge.make_embedder()

    chunks = knowledge.chunk_policy(
        config.POLICY_TEXT
    )

    index = knowledge.build_index(
        chunks,
        embedder,
    )

    llm = knowledge.make_llm()
    desk = LeaveDesk()

    policy_agent = PolicyAgent(
        llm,
        embedder,
        index,
    )

    action_agent = ActionAgent(
        llm,
        desk,
    )

    coordinator = Coordinator(
        policy_agent,
        action_agent,
    )

    return coordinator, desk, index


def run_demo():
    coordinator, desk, index = build_coordinator()

    print("Indexed chunks:", len(index))

    results = []

    for text in config.REQUESTS:
        result = coordinator.process(text)
        results.append(result)
        print_result(result)

    print()
    print("Summary:", summarize(results))
    print("Leaves:", desk.leaves)
    print("A2A messages:", len(coordinator.log))


def run_interactive():
    coordinator, _, index = build_coordinator()

    print("Indexed chunks:", len(index))

    while True:
        text = input(
            "Leave request (or exit): "
        ).strip()

        if not text or text.lower() in {
            "exit",
            "quit",
        }:
            break

        result = coordinator.process(text)
        print_result(result)


if __name__ == "__main__":
    if "--check" in sys.argv:
        check_oci()

    elif "--interactive" in sys.argv:
        run_interactive()

    else:
        run_demo()
