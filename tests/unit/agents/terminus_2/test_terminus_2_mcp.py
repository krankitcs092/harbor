"""Unit tests for Terminus 2 MCP server integration.

Terminus 2 doesn't have native MCP support — it injects MCP server info
into the instruction prompt so the agent knows what servers are available.
"""

from harbor.models.task.config import MCPServerConfig


class TestMcpPromptInjection:
    """Test that MCP server info is appended to the instruction."""

    @staticmethod
    def _build_augmented_instruction(
        instruction: str, mcp_servers: list[MCPServerConfig]
    ) -> str:
        """Replicate the MCP augmentation logic from Terminus2.run()."""
        augmented = instruction
        if mcp_servers:
            mcp_info = (
                "\n\nMCP Servers:\nThe following MCP servers are available for this task. "
                "You can use the `python3` MCP client libraries to connect to them.\n"
            )
            for s in mcp_servers:
                if s.transport == "stdio":
                    args_str = " ".join(s.args)
                    mcp_info += f"- {s.name}: stdio transport, command: {s.command} {args_str}\n"
                else:
                    mcp_info += f"- {s.name}: {s.transport} transport, url: {s.url}\n"
            augmented = instruction + mcp_info
        return augmented

    def test_no_mcp_servers_unchanged(self):
        instruction = "Fix the bug in main.py"
        result = self._build_augmented_instruction(instruction, [])
        assert result == instruction

    def test_sse_server(self):
        servers = [
            MCPServerConfig(
                name="mcp-server", transport="sse", url="http://mcp-server:8000/sse"
            )
        ]
        result = self._build_augmented_instruction("Fix the bug", servers)

        assert "MCP Servers:" in result
        assert "mcp-server" in result
        assert "sse transport" in result
        assert "http://mcp-server:8000/sse" in result

    def test_streamable_http_server(self):
        servers = [
            MCPServerConfig(
                name="http-server",
                transport="streamable-http",
                url="http://mcp-server:8000/mcp",
            )
        ]
        result = self._build_augmented_instruction("Fix the bug", servers)

        assert "http-server" in result
        assert "streamable-http transport" in result
        assert "http://mcp-server:8000/mcp" in result

    def test_stdio_server(self):
        servers = [
            MCPServerConfig(
                name="stdio-server",
                transport="stdio",
                command="npx",
                args=["-y", "my-mcp"],
            )
        ]
        result = self._build_augmented_instruction("Fix the bug", servers)

        assert "stdio-server" in result
        assert "stdio transport" in result
        assert "npx" in result
        assert "-y my-mcp" in result

    def test_multiple_servers(self):
        servers = [
            MCPServerConfig(name="server-a", transport="sse", url="http://a:8000/sse"),
            MCPServerConfig(name="server-b", transport="stdio", command="server-b"),
        ]
        result = self._build_augmented_instruction("Fix the bug", servers)

        assert "server-a" in result
        assert "server-b" in result

    def test_original_instruction_preserved(self):
        instruction = "Fix the critical bug in authentication module"
        servers = [
            MCPServerConfig(
                name="mcp-server", transport="sse", url="http://mcp-server:8000/sse"
            )
        ]
        result = self._build_augmented_instruction(instruction, servers)

        assert result.startswith(instruction)
        assert "MCP Servers:" in result

    def test_split_trajectory_on_summarization_adds_handoff_user_step(self, tmp_path):
        from harbor.agents.terminus_2.terminus_2 import Terminus2, Step

        agent_dir = tmp_path / "agent"
        agent_dir.mkdir(parents=True, exist_ok=True)

        from harbor.models.agent.context import AgentContext

        t2 = Terminus2(logs_dir=agent_dir, model_name="test-model", trajectory_config={"linear_history": True})
        t2._linear_history = True
        t2._summarization_count = 1
        t2._session_id = "session-id"
        t2._context = AgentContext()

        # Simulate pre-summarization trajectory
        t2._trajectory_steps = [
            Step(step_id=1, timestamp="2026-01-01T00:00:00Z", source="system", message="init"),
            Step(step_id=2, timestamp="2026-01-01T00:00:01Z", source="agent", message="do something"),
        ]

        class DummyChat:
            def __init__(self):
                self.messages = [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "question_prompt"},
                    {"role": "assistant", "content": "model_questions"},
                ]

        t2._chat = DummyChat()

        t2._split_trajectory_on_summarization("Here are the answers.")

        # main trajectory should exist as a dump from prior segment
        main_path = agent_dir / "trajectory.json"
        assert main_path.exists(), "Main trajectory file should be created on summarization split"

        # continuation trajectory should contain handoff prompt as user entry
        assert t2._trajectory_steps[-1].source == "user"
        assert "Here are the answers" in t2._trajectory_steps[-1].message
