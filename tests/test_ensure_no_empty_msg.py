from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.middleware.ensure_no_empty_msg import (
    check_if_confirming_completion,
    check_if_github_issue_comment_posted,
    check_if_linear_comment_posted,
    check_if_model_messaged_user,
    check_if_no_op,
    check_if_slack_final_answer_already_sent,
    check_if_slack_reply_after_confirming_completion,
    ensure_no_empty_msg,
    get_every_message_since_last_human,
)


class TestGetEveryMessageSinceLastHuman:
    def test_returns_messages_after_last_human(self) -> None:
        state = {
            "messages": [
                HumanMessage(content="first human"),
                AIMessage(content="ai response"),
                HumanMessage(content="second human"),
                AIMessage(content="final ai"),
            ]
        }

        result = get_every_message_since_last_human(state)

        assert len(result) == 1
        assert result[0].content == "final ai"

    def test_returns_all_messages_when_no_human(self) -> None:
        state = {
            "messages": [
                AIMessage(content="ai 1"),
                AIMessage(content="ai 2"),
            ]
        }

        result = get_every_message_since_last_human(state)

        assert len(result) == 2
        assert result[0].content == "ai 1"
        assert result[1].content == "ai 2"

    def test_returns_empty_when_human_is_last(self) -> None:
        state = {
            "messages": [
                AIMessage(content="ai response"),
                HumanMessage(content="human last"),
            ]
        }

        result = get_every_message_since_last_human(state)

        assert len(result) == 0

    def test_returns_multiple_messages_after_human(self) -> None:
        state = {
            "messages": [
                HumanMessage(content="human"),
                AIMessage(content="ai 1"),
                ToolMessage(content="tool result", tool_call_id="123"),
                AIMessage(content="ai 2"),
            ]
        }

        result = get_every_message_since_last_human(state)

        assert len(result) == 3
        assert result[0].content == "ai 1"
        assert result[1].content == "tool result"
        assert result[2].content == "ai 2"


class TestCheckIfModelMessagedUser:
    def test_returns_true_for_slack_thread_reply(self) -> None:
        messages = [
            ToolMessage(content="sent", tool_call_id="123", name="slack_thread_reply"),
        ]

        assert check_if_model_messaged_user(messages) is True

    def test_returns_true_for_linear_comment(self) -> None:
        messages = [
            ToolMessage(content="commented", tool_call_id="123", name="linear_comment"),
        ]

        assert check_if_model_messaged_user(messages) is True

    def test_returns_false_for_other_tools(self) -> None:
        messages = [
            ToolMessage(content="result", tool_call_id="123", name="bash"),
            ToolMessage(content="result", tool_call_id="456", name="read_file"),
        ]

        assert check_if_model_messaged_user(messages) is False

    def test_returns_false_for_empty_list(self) -> None:
        assert check_if_model_messaged_user([]) is False


class TestCheckIfGithubIssueCommentPosted:
    def test_returns_true_for_issue_comment_body_file_command(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "bash",
                        "args": {
                            "command": (
                                "gh issue comment 42 --repo example-owner/example-repo "
                                "--body-file github-issue-42-response.md"
                            )
                        },
                        "id": "1",
                    }
                ],
            ),
            ToolMessage(content="posted", tool_call_id="1", name="bash"),
        ]

        assert check_if_github_issue_comment_posted(messages) is True

    def test_returns_false_without_body_file_command(self) -> None:
        messages = [
            ToolMessage(
                content="wrote github-issue-42-response.md",
                tool_call_id="1",
                name="bash",
            ),
        ]

        assert check_if_github_issue_comment_posted(messages) is False

    def test_returns_false_when_body_file_command_fails(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "bash",
                        "args": {
                            "command": (
                                "gh issue comment 42 --repo example-owner/example-repo "
                                "--body-file github-issue-42-response.md"
                            )
                        },
                        "id": "1",
                    }
                ],
            ),
            ToolMessage(content="Error: authentication failed", tool_call_id="1", name="bash"),
        ]

        assert check_if_github_issue_comment_posted(messages) is False


class TestCheckIfLinearCommentPosted:
    def test_returns_true_for_successful_linear_comment(self) -> None:
        messages = [
            ToolMessage(content='{"success": true}', tool_call_id="123", name="linear_comment"),
        ]

        assert check_if_linear_comment_posted(messages) is True

    def test_returns_false_for_failed_linear_comment(self) -> None:
        messages = [
            ToolMessage(content='{"success": false, "error": "failed"}', tool_call_id="123", name="linear_comment"),
        ]

        assert check_if_linear_comment_posted(messages) is False

    def test_returns_false_without_linear_comment(self) -> None:
        messages = [
            ToolMessage(content="done", tool_call_id="123", name="bash"),
        ]

        assert check_if_linear_comment_posted(messages) is False


class TestCheckIfConfirmingCompletion:
    def test_returns_true_when_confirming_completion_called(self) -> None:
        messages = [
            ToolMessage(content="confirmed", tool_call_id="123", name="confirming_completion"),
        ]

        assert check_if_confirming_completion(messages) is True

    def test_returns_false_for_other_tools(self) -> None:
        messages = [
            ToolMessage(content="result", tool_call_id="123", name="bash"),
        ]

        assert check_if_confirming_completion(messages) is False

    def test_returns_false_for_empty_list(self) -> None:
        assert check_if_confirming_completion([]) is False

    def test_finds_confirming_completion_among_other_messages(self) -> None:
        messages = [
            AIMessage(content="working"),
            ToolMessage(content="done", tool_call_id="1", name="bash"),
            ToolMessage(content="confirmed", tool_call_id="2", name="confirming_completion"),
            AIMessage(content="finished"),
        ]

        assert check_if_confirming_completion(messages) is True


class TestCheckIfNoOp:
    def test_returns_true_when_no_op_called(self) -> None:
        messages = [
            ToolMessage(content="noop", tool_call_id="123", name="no_op"),
        ]

        assert check_if_no_op(messages) is True

    def test_returns_false_for_unnamed_tool_message(self) -> None:
        messages = [
            ToolMessage(content="noop", tool_call_id="123"),
        ]

        assert check_if_no_op(messages) is False


class TestCheckIfSlackReplyAfterConfirmingCompletion:
    def test_returns_true_when_slack_reply_follows_confirmation(self) -> None:
        messages = [
            ToolMessage(content="confirmed", tool_call_id="1", name="confirming_completion"),
            ToolMessage(
                content='{"success": true}',
                tool_call_id="2",
                name="slack_thread_reply",
            ),
        ]

        assert check_if_slack_reply_after_confirming_completion(messages) is True

    def test_returns_false_when_slack_reply_precedes_confirmation(self) -> None:
        messages = [
            ToolMessage(
                content='{"success": true}',
                tool_call_id="1",
                name="slack_thread_reply",
            ),
            ToolMessage(content="confirmed", tool_call_id="2", name="confirming_completion"),
        ]

        assert check_if_slack_reply_after_confirming_completion(messages) is False

    def test_returns_false_when_slack_reply_failed(self) -> None:
        messages = [
            ToolMessage(content="confirmed", tool_call_id="1", name="confirming_completion"),
            ToolMessage(
                content='{"success": false}',
                tool_call_id="2",
                name="slack_thread_reply",
            ),
        ]

        assert check_if_slack_reply_after_confirming_completion(messages) is False


class TestCheckIfSlackFinalAnswerAlreadySent:
    def test_returns_true_when_successful_slack_reply_matches_final_answer(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "slack_thread_reply",
                        "args": {
                            "message": (
                                "Updated the draft PR summary for "
                                "<https://github.com/DPasare/shopizer/pull/5>:\n\n"
                                "• Description now clearly says the README revision was updated"
                            )
                        },
                        "id": "call-1",
                    }
                ],
            ),
            ToolMessage(
                content='{"success": true}',
                tool_call_id="call-1",
                name="slack_thread_reply",
            ),
            AIMessage(
                content=(
                    "Updated the draft PR summary for "
                    "https://github.com/DPasare/shopizer/pull/5:\n\n"
                    "- Description now clearly says the README revision was updated"
                ),
            ),
        ]

        assert check_if_slack_final_answer_already_sent(messages) is True

    def test_returns_false_when_slack_reply_was_only_progress(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "slack_thread_reply",
                        "args": {"message": "Sure - I will update the PR summary now."},
                        "id": "call-1",
                    }
                ],
            ),
            ToolMessage(
                content='{"success": true}',
                tool_call_id="call-1",
                name="slack_thread_reply",
            ),
            AIMessage(content="Updated the draft PR summary for https://example.test/pr/5"),
        ]

        assert check_if_slack_final_answer_already_sent(messages) is False


class TestEnsureNoEmptyMsgNotify:
    def _make_runtime(self) -> MagicMock:
        return MagicMock()

    def _make_github_runtime(self) -> MagicMock:
        runtime = MagicMock()
        runtime.context = {
            "github_issue": {"number": 42},
            "repo": {"owner": "example-owner", "name": "example-repo"},
        }
        return runtime

    def _make_linear_runtime(self) -> MagicMock:
        runtime = MagicMock()
        runtime.context = {"linear_issue": {"id": "issue-id-123"}}
        return runtime

    def _make_slack_runtime(self) -> MagicMock:
        runtime = MagicMock()
        runtime.context = {
            "source": "slack",
            "slack_thread": {
                "channel_id": "C123",
                "thread_ts": "123.456",
            },
        }
        return runtime

    def test_returns_none_when_user_messaged(self) -> None:
        empty_ai = AIMessage(content="")
        state = {
            "messages": [
                HumanMessage(content="fix the bug"),
                ToolMessage(content="message sent", tool_call_id="1", name="slack_thread_reply"),
                empty_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_runtime())

        assert result is None

    def test_returns_none_with_linear_comment(self) -> None:
        empty_ai = AIMessage(content="")
        state = {
            "messages": [
                HumanMessage(content="fix the bug"),
                ToolMessage(content="commented", tool_call_id="1", name="linear_comment"),
                empty_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_linear_runtime())

        assert result is None

    def test_injects_no_op_when_user_not_messaged(self) -> None:
        empty_ai = AIMessage(content="")
        state = {
            "messages": [
                HumanMessage(content="fix the bug"),
                ToolMessage(content="result", tool_call_id="1", name="bash"),
                empty_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_runtime())

        assert result is not None
        assert len(result["messages"]) == 2
        assert result["messages"][0].tool_calls[0]["name"] == "no_op"
        assert result["messages"][1].name == "no_op"

    def test_no_op_message_mentions_linear_comment_for_linear_task(self) -> None:
        empty_ai = AIMessage(content="")
        state = {
            "messages": [
                HumanMessage(content="analyze the repo"),
                ToolMessage(content="result", tool_call_id="1", name="bash"),
                empty_ai,
            ]
        }
        result = ensure_no_empty_msg.after_model(state, self._make_linear_runtime())

        assert result is not None
        assert "linear_comment" in result["messages"][1].content
        assert "issue-id-123" in result["messages"][1].content

    def test_linear_task_injects_completion_warning_until_comment_is_posted(self) -> None:
        final_ai = AIMessage(content="Here is the answer.")
        state = {
            "messages": [
                HumanMessage(content="analyze the repo"),
                ToolMessage(content="result", tool_call_id="1", name="bash"),
                final_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_linear_runtime())

        assert result is not None
        assert result["messages"][0].tool_calls[0]["name"] == "confirming_completion"
        assert "Linear reply is still missing" in result["messages"][1].content
        assert "linear_comment" in result["messages"][1].content
        assert "issue-id-123" in result["messages"][1].content

    def test_linear_task_repeats_warning_after_confirming_completion(self) -> None:
        final_ai = AIMessage(content="Here is the answer again.")
        state = {
            "messages": [
                HumanMessage(content="analyze the repo"),
                ToolMessage(content="result", tool_call_id="1", name="bash"),
                ToolMessage(content="confirmed", tool_call_id="2", name="confirming_completion"),
                final_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_linear_runtime())

        assert result is not None
        assert result["messages"][0].tool_calls[0]["name"] == "confirming_completion"
        assert "linear_comment" in result["messages"][1].content

    def test_linear_task_allows_completion_after_linear_comment(self) -> None:
        final_ai = AIMessage(content="Done.")
        state = {
            "messages": [
                HumanMessage(content="analyze the repo"),
                ToolMessage(content='{"success": true}', tool_call_id="1", name="linear_comment"),
                final_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_linear_runtime())

        assert result is None

    def test_returns_none_when_only_user_messaged(self) -> None:
        empty_ai = AIMessage(content="")
        state = {
            "messages": [
                HumanMessage(content="fix the bug"),
                ToolMessage(content="message sent", tool_call_id="1", name="slack_thread_reply"),
                empty_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_runtime())

        assert result is None

    def test_slack_progress_reply_does_not_satisfy_final_answer_delivery(self) -> None:
        final_ai = AIMessage(content="Final answer for Slack")
        state = {
            "messages": [
                HumanMessage(content="analyze this"),
                ToolMessage(
                    content='{"success": true}',
                    tool_call_id="1",
                    name="slack_thread_reply",
                ),
                final_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_slack_runtime())

        assert result is not None
        assert result["messages"][0].tool_calls[0]["name"] == "confirming_completion"
        assert result["messages"][1].name == "confirming_completion"
        assert "slack_thread_reply" in result["messages"][1].content

    def test_slack_matching_final_reply_does_not_trigger_duplicate_reply(self) -> None:
        final_text = (
            "Updated the draft PR summary for https://github.com/DPasare/shopizer/pull/5:\n\n"
            "- Description now clearly says the README revision was updated"
        )
        state = {
            "messages": [
                HumanMessage(content="update the PR summary"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "slack_thread_reply",
                            "args": {
                                "message": final_text.replace(
                                    "https://github.com/DPasare/shopizer/pull/5",
                                    "<https://github.com/DPasare/shopizer/pull/5>",
                                )
                            },
                            "id": "call-1",
                        }
                    ],
                ),
                ToolMessage(
                    content='{"success": true}',
                    tool_call_id="call-1",
                    name="slack_thread_reply",
                ),
                AIMessage(content=final_text),
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_slack_runtime())

        assert result is None

    def test_slack_empty_reply_waits_for_reply_after_completion_confirmation(self) -> None:
        empty_ai = AIMessage(content="")
        state = {
            "messages": [
                HumanMessage(content="analyze this"),
                ToolMessage(
                    content='{"success": true}',
                    tool_call_id="1",
                    name="slack_thread_reply",
                ),
                ToolMessage(
                    content="confirmed",
                    tool_call_id="2",
                    name="confirming_completion",
                ),
                empty_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_slack_runtime())

        assert result is not None
        assert result["messages"][0].tool_calls[0]["name"] == "no_op"
        assert result["messages"][1].name == "no_op"
        assert "slack_thread_reply" in result["messages"][1].content

    def test_github_issue_injects_completion_warning_until_comment_is_posted(self) -> None:
        final_ai = AIMessage(content="I posted a GitHub reply.")
        state = {
            "messages": [
                HumanMessage(content="Please work on the following GitHub issue"),
                ToolMessage(
                    content="wrote github-issue-42-response.md",
                    tool_call_id="1",
                    name="bash",
                ),
                final_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_github_runtime())

        assert result is not None
        assert result["messages"][0].tool_calls[0]["name"] == "confirming_completion"
        assert "gh issue comment 42 --repo example-owner/example-repo --body-file" in result[
            "messages"
        ][1].content

    def test_github_issue_allows_completion_after_body_file_comment_command(self) -> None:
        final_ai = AIMessage(content="Done.")
        state = {
            "messages": [
                HumanMessage(content="Please work on the following GitHub issue"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "bash",
                            "args": {
                                "command": (
                                    "gh issue comment 42 --repo example-owner/example-repo "
                                    "--body-file github-issue-42-response.md"
                                )
                            },
                            "id": "1",
                        }
                    ],
                ),
                ToolMessage(content="posted", tool_call_id="1", name="bash"),
                final_ai,
            ]
        }

        result = ensure_no_empty_msg.after_model(state, self._make_github_runtime())

        assert result is None
