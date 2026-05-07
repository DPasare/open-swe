import re
from typing import Any
from uuid import uuid4

from langchain.agents.middleware import AgentState, after_model
from langchain_core.messages import AnyMessage, ToolMessage
from langgraph.runtime import Runtime


def get_every_message_since_last_human(state: AgentState) -> list[AnyMessage]:
    messages = state["messages"]
    last_human_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].type == "human":
            last_human_idx = i
            break
    return messages[last_human_idx + 1 :]


def check_if_model_messaged_user(messages: list[AnyMessage]) -> bool:
    for msg in messages:
        if msg.type == "tool" and msg.name in [
            "slack_thread_reply",
            "linear_comment",
        ]:
            return True
    return False


def check_if_linear_comment_posted(messages: list[AnyMessage]) -> bool:
    """Return true after a Linear comment tool call succeeds."""
    for msg in messages:
        if msg.type != "tool" or msg.name != "linear_comment":
            continue
        return not _looks_like_failed_command_output(_get_text(msg))
    return False


def _stringify_tool_calls(message: AnyMessage) -> str:
    tool_calls = getattr(message, "tool_calls", None) or []
    if not tool_calls:
        return ""
    return " ".join(str(tool_call) for tool_call in tool_calls)


def _has_github_body_file_comment_command(text: str) -> bool:
    return bool(
        re.search(
            r"\bgh\s+(?:issue|pr)\s+comment\b[\s\S]*\s--body-file\s+\S+",
            text,
        )
    )


def _looks_like_failed_command_output(text: str) -> bool:
    normalized = text.lower()
    failure_markers = [
        "exit code: 1",
        "exit status 1",
        "error:",
        "failed",
        "fatal:",
        "not recognized",
        "unexpected at this time",
    ]
    return any(marker in normalized for marker in failure_markers)


def check_if_github_issue_comment_posted(messages: list[AnyMessage]) -> bool:
    """Return true after the required GitHub body-file comment command succeeds."""
    pending_comment_command = False
    for msg in messages:
        message_text = _get_text(msg)
        tool_call_text = _stringify_tool_calls(msg)
        if _has_github_body_file_comment_command(tool_call_text):
            pending_comment_command = True
            continue

        if _has_github_body_file_comment_command(message_text):
            return not _looks_like_failed_command_output(message_text)

        if pending_comment_command and msg.type == "tool":
            return not _looks_like_failed_command_output(message_text)

    return False


def check_if_confirming_completion(messages: list[AnyMessage]) -> bool:
    for msg in messages:
        if msg.type == "tool" and msg.name == "confirming_completion":
            return True
    return False


def check_if_no_op(messages: list[AnyMessage]) -> bool:
    for msg in messages:
        if msg.type == "tool" and msg.name == "no_op":
            return True
    return False


def _get_text(message: AnyMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict):
                text_parts.append(str(block.get("text", "")))
        return "".join(text_parts)
    return str(content or "")


def _linear_completion_instruction(runtime: Runtime) -> str:
    ticket_id = _linear_completion_context(runtime)
    if not ticket_id:
        return ""

    return (
        " This is a Linear-triggered task. Before ending, call "
        f"`linear_comment` with ticket_id `{ticket_id}` and the final summary. "
        "Do not claim the Linear reply was posted until that tool call succeeds."
    )


def _linear_completion_context(runtime: Runtime) -> str | None:
    context = getattr(runtime, "context", None)
    linear_issue = {}
    if isinstance(context, dict):
        linear_issue = context.get("linear_issue") or {}

    ticket_id = linear_issue.get("id") if isinstance(linear_issue, dict) else None
    return ticket_id if isinstance(ticket_id, str) and ticket_id else None


def _github_issue_completion_context(runtime: Runtime) -> tuple[int | None, str | None]:
    context = getattr(runtime, "context", None)
    if not isinstance(context, dict):
        return None, None

    github_issue = context.get("github_issue") or {}
    repo = context.get("repo") or {}
    if not isinstance(github_issue, dict):
        return None, None

    issue_number = github_issue.get("number")
    if not isinstance(issue_number, int):
        return None, None

    repo_full_name = None
    if isinstance(repo, dict):
        owner = repo.get("owner")
        name = repo.get("name")
        if owner and name:
            repo_full_name = f"{owner}/{name}"

    return issue_number, repo_full_name


def _github_issue_completion_instruction(runtime: Runtime) -> str:
    issue_number, repo_full_name = _github_issue_completion_context(runtime)
    if issue_number is None:
        return ""

    repo_arg = f" --repo {repo_full_name}" if repo_full_name else ""
    return (
        " This is a GitHub-triggered task. Before ending, write the complete "
        "Markdown response to a local `.md` file and post it with "
        f"`gh issue comment {issue_number}{repo_arg} --body-file <path-to-response.md>`. "
        "Do not claim the GitHub reply was posted until that command succeeds."
    )


@after_model
def ensure_no_empty_msg(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    last_msg = state["messages"][-1]
    has_contents = bool(_get_text(last_msg))
    has_tool_calls = bool(last_msg.tool_calls)
    if not has_tool_calls and not has_contents:
        messages_since_last_human = get_every_message_since_last_human(state)
        is_github_issue_task = _github_issue_completion_context(runtime)[0] is not None
        is_linear_task = _linear_completion_context(runtime) is not None
        if (
            check_if_no_op(messages_since_last_human)
            and not is_github_issue_task
            and not is_linear_task
        ):
            return None

        if (
            is_github_issue_task and check_if_github_issue_comment_posted(messages_since_last_human)
        ):
            return None

        if is_linear_task and check_if_linear_comment_posted(messages_since_last_human):
            return None

        if not is_linear_task and check_if_model_messaged_user(messages_since_last_human):
            return None

        tc_id = str(uuid4())
        last_msg.tool_calls = [{"name": "no_op", "args": {}, "id": tc_id}]
        no_op_tool_msg = ToolMessage(
            content="No operation performed."
            + "Please continue with the task, ensuring you ALWAYS call at least one tool in"
            + " every message unless you are absolutely sure the task has been fully completed."
            + _linear_completion_instruction(runtime)
            + _github_issue_completion_instruction(runtime),
            name="no_op",
            tool_call_id=tc_id,
        )

        return {"messages": [last_msg, no_op_tool_msg]}

    if has_contents and not has_tool_calls:
        messages_since_last_human = get_every_message_since_last_human(state)

        if _linear_completion_context(runtime) is not None:
            if check_if_linear_comment_posted(messages_since_last_human):
                return None

            tc_id = str(uuid4())
            last_msg.tool_calls = [{"name": "confirming_completion", "args": {}, "id": tc_id}]
            no_op_tool_msg = ToolMessage(
                content="Linear reply is still missing." + _linear_completion_instruction(runtime),
                name="confirming_completion",
                tool_call_id=tc_id,
            )

            return {"messages": [last_msg, no_op_tool_msg]}

        if _github_issue_completion_context(runtime)[0] is not None:
            if check_if_github_issue_comment_posted(messages_since_last_human):
                return None

            tc_id = str(uuid4())
            last_msg.tool_calls = [{"name": "confirming_completion", "args": {}, "id": tc_id}]
            no_op_tool_msg = ToolMessage(
                content="GitHub issue reply is still missing."
                + _github_issue_completion_instruction(runtime),
                name="confirming_completion",
                tool_call_id=tc_id,
            )

            return {"messages": [last_msg, no_op_tool_msg]}

        if check_if_model_messaged_user(
            messages_since_last_human
        ) or check_if_confirming_completion(messages_since_last_human):
            return None

        tc_id = str(uuid4())
        last_msg.tool_calls = [{"name": "confirming_completion", "args": {}, "id": tc_id}]
        no_op_tool_msg = ToolMessage(
            content="Confirming task completion. I see you did not call a tool, which would end the task, however you haven't called a tool to message the user or open a pull request."
            + "This may indicate premature termination - please ensure you fully complete the task before ending it. "
            + "If you do not call any tools it will end the task.",
            name="confirming_completion",
            tool_call_id=tc_id,
        )

        return {"messages": [last_msg, no_op_tool_msg]}

    return None
