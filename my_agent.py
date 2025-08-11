# my_agent.py
import os
from crewai import Agent, Task, Crew
try:
    from langchain_ollama import ChatOllama  # type: ignore
except Exception:
    from langchain_community.chat_models import ChatOllama  # type: ignore
try:
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception:
    ChatOpenAI = None  # type: ignore
from dotenv import load_dotenv

# Load environment variables from your .env file
load_dotenv()

def _make_llm():
    model_name = os.getenv("MODEL_NAME", "").strip()
    api_base = os.getenv("API_BASE", "").strip()
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    if model_name.lower().startswith("openai/") and ChatOpenAI is not None:
        openai_model = model_name.split("/", 1)[1]
        if api_key and not os.getenv("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = api_key
        return ChatOpenAI(
            model=openai_model,
            base_url=api_base if api_base else None,
            temperature=0.2,
        )
    # Default to Ollama
    return ChatOllama(
        model=model_name,
        base_url=api_base if api_base else None,
    )

llm = _make_llm()

# This is the main function that SWE-bench's harness will call.
# It MUST be named exactly like this and accept these arguments.
def solve_task(problem_statement: str, **kwargs) -> str:
    """
    This function is the entry point for the SWE-bench harness.
    It takes the problem statement and should return the generated patch string.
    """
    print("🚀 CrewAI Agent has been activated to solve the task...")

    # Define our expert Software Engineer agent
    engineer = Agent(
        role='Principal Software Engineer',
        goal=f"""Analyze the provided GitHub issue and generate a unified diff patch that fixes it.
        Strict requirements:
        - Output ONLY the unified diff (no markdown code fences, no prose)
        - Use exact headers: '--- a/<repo-relative-path>' and '+++ b/<repo-relative-path>'
        - Make sure paths are correct for the repository layout
        - Ensure every hunk is complete and the output ends with a newline

        Example format:
        --- a/swebench/harness/constants.py
        +++ b/swebench/harness/constants.py
        @@ -1,5 +1,5 @@
         # some context line that is unchanged
        -a line of code to be removed
        +a line of code to be added
         # another context line
        """,
        backstory=(
            "You are a world-class engineer from a top-tier tech company, renowned for your ability "
            "to quickly understand complex codebases and provide high-quality bug fixes. You are a master "
            "of creating precise, production-ready code patches in the unified diff format."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    # Define the task for the agent
    fix_issue_task = Task(
        description=f"""Here is the GitHub issue that needs to be resolved:
        ---
        {problem_statement}
        ---
        Your mission is to generate a patch file in the unified diff format that fixes this issue.
        Carefully read the issue to understand the context, the bug, and the expected behavior.
        Your final answer MUST be a single markdown code block containing the complete patch.
        Do not include any explanation, preamble, or other text outside the code block.
        """,
        expected_output="A single markdown code block containing the code patch in the unified diff format.",
        agent=engineer
    )

    # Form the one-agent crew
    crew = Crew(
        agents=[engineer],
        tasks=[fix_issue_task],
        verbose=True
    )

    # Execute the task
    print("🤖 Kicking off the crew...")
    patch_result = crew.kickoff()

    print("✅ CrewAI work complete.")
    print("--- Generated Patch by Agent ---")
    print(patch_result)
    print("------------------------------")

    return patch_result