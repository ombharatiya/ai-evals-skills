"""Every export format the README names, and the messages when a file can't be read."""
import json
import unittest

from support import Case

from ai_evals_cli.traces import InputError, load_traces, sample

J = json.dumps


def span(key, value):
    return {"key": key, "value": {"stringValue": J(value)}}


OTEL = {"resourceSpans": [{"scopeSpans": [{"spans": [
    {"traceId": "T", "spanId": "S1", "name": "chat", "attributes": [
        span("gen_ai.input.messages", [
            {"role": "user", "parts": [{"type": "text", "content": "Paris?"}]},
            {"role": "assistant", "parts": [{"type": "tool_call", "id": "1", "name": "get_weather", "arguments": {"location": "Paris"}}]},
            {"role": "tool", "parts": [{"type": "tool_call_response", "id": "1", "response": "rainy"}]}]),
        span("gen_ai.output.messages", [{"role": "assistant", "parts": [{"type": "text", "content": "Rain."}], "finish_reason": "stop"}])]},
    {"traceId": "T", "spanId": "S2", "name": "db", "attributes": []}]}]}]}

# name, file name, content, then the id, question, answer and message roles that should come out
SHAPES = (
    ("starter rows", "a.jsonl", {"id": "t1", "query": "q", "response": "r"}, "t1", "q", "r", []),
    ("OpenAI chat", "a.jsonl", {"id": "c1", "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi?"},
                                                         {"role": "assistant", "content": "Hello"}]},
     "c1", "Hi?", "Hello", ["system", "user", "assistant"]),
    ("OpenAI request and response", "a.jsonl", {"id": "x", "request": {"messages": [{"role": "user", "content": "Hi?"}]},
                                               "response": {"choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}}]}},
     "x", "Hi?", "Hello", ["user", "assistant"]),
    ("OpenAI Responses", "a.json", [{"id": "r1", "input": "Weather?", "output": [
        {"type": "reasoning", "summary": []}, {"type": "function_call", "name": "get_weather", "arguments": "{\"c\":1}"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Sunny"}]}]}],
     "r1", None, "Sunny", ["user", "assistant", "assistant"]),
    ("Anthropic with tools", "a.jsonl", {"id": "a1", "messages": [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": [{"type": "text", "text": "Checking"}, {"type": "tool_use", "id": "1", "name": "get_weather", "input": {"city": "Paris"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "rainy"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "It is raining."}]}]},
     "a1", None, "It is raining.", ["user", "assistant", "tool", "assistant"]),
    ("LangSmith", "a.json", [{"id": "run1", "name": "chain", "inputs": {"question": "Refund?", "context": "doc"}, "outputs": {"answer": "30 days"}}],
     "run1", "Refund?", "30 days", []),
    ("LangChain messages", "a.jsonl", {"id": "run2", "inputs": {"messages": [[{"lc": 1, "type": "constructor", "id": ["langchain", "schema", "messages", "HumanMessage"],
                                                                             "kwargs": {"content": "Hi"}}]]},
                                      "outputs": {"messages": [{"role": "assistant", "content": "Yo"}]}},
     "run2", "Hi", "Yo", ["user", "assistant"]),
    ("Langfuse CSV", "a.csv", 'id,input,output\nlf1,"{""messages"":[{""role"":""user"",""content"":""Hi""}]}","{""role"":""assistant"",""content"":""Yo""}"\n',
     "lf1", "Hi", "Yo", ["user", "assistant"]),
    ("Braintrust", "a.jsonl", {"id": "b1", "input": "Q", "output": "A", "expected": "E", "scores": {"Fact": 0.5}}, "b1", "Q", "A", []),
    ("promptfoo", "a.json", {"results": {"results": [{"id": "p1", "vars": {"question": "Q1"}, "response": {"output": "A1"}, "success": True}]}}, "p1", "Q1", "A1", []),
    ("DeepEval", "a.json", [{"id": "d1", "input": "Q", "actual_output": "A", "retrieval_context": ["c1"]}], "d1", "Q", "A", []),
    ("Ragas", "a.jsonl", {"id": "g1", "user_input": "Q", "response": "A", "retrieved_contexts": ["c"]}, "g1", "Q", "A", []),
    ("OpenTelemetry", "a.json", OTEL, "S1", None, "Rain.", ["user", "assistant", "tool", "assistant"]),
    ("Phoenix, flat", "a.jsonl", {"context.span_id": "p1", "attributes.llm.input_messages.0.message.role": "user", "attributes.llm.input_messages.0.message.content": "Hi",
                                  "attributes.llm.output_messages.0.message.role": "assistant", "attributes.llm.output_messages.0.message.content": "Yo"},
     "p1", "Hi", "Yo", ["user", "assistant"]),
    ("Phoenix, nested", "a.json", [{"context": {"trace_id": "t", "span_id": "s"}, "attributes": {"input": {"value": "Q"}, "output": {"value": "A"}}}], "s", "Q", "A", []),
    ("ShareGPT", "a.json", [{"id": "s1", "conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Yo"}]}], "s1", "Hi", "Yo", ["user", "assistant"]),
    ("Gemini", "a.jsonl", {"id": "m1", "contents": [{"role": "user", "parts": [{"text": "Hi"}]}, {"role": "model", "parts": [{"text": "Yo"}]}]},
     "m1", "Hi", "Yo", ["user", "assistant"]),
    ("semicolons", "a.csv", "id;question;answer\n7;What, now?;That\n", "7", "What, now?", "That", []),
    ("tabs", "a.tsv", "id\tquestion\tanswer\n8\tWhat?\tThat\n", "8", "What?", "That", []),
    ("byte-order mark and Windows line ends", "a.jsonl", "\ufeff" + J({"id": "w", "query": "q", "response": "r"}) + "\r\n", "w", "q", "r", []),
    ("an answer that is JSON stays JSON", "a.jsonl", {"id": "j1", "input": "Extract", "output": "{\"answer\": \"yes\"}"}, "j1", "Extract", "{\"answer\": \"yes\"}", []),
)


class Shapes(Case):
    def test_known_exports(self):
        for name, file, content, id_, query, response, roles in SHAPES:
            with self.subTest(name):
                text = content if isinstance(content, str) else J(content) + "\n"
                traces, _ = load_traces(str(self.write(file, text)))
                self.assertEqual(len(traces), 1)
                got = traces[0]
                self.assertEqual((got.id, got.response, [m["role"] for m in got.messages]), (id_, response, roles))
                if query is not None:
                    self.assertEqual(got.query, query)

    def test_tool_calls_and_results_are_kept(self):
        traces, notes = load_traces(str(self.write("otel.json", J(OTEL))))
        calls = [c for m in traces[0].messages for c in m["calls"]]
        self.assertEqual(calls, [{"name": "get_weather", "args": '{"location": "Paris"}'}])
        self.assertIn("rainy", [m["text"] for m in traces[0].messages])
        self.assertIn("skipped 1 row", notes[0])  # the database span has no text

    def test_a_folder_of_files(self):
        self.write("day/a.jsonl", [{"id": "1", "query": "q", "response": "r"}])
        self.write("day/b.csv", "id,question,answer\n2,q,r\n")
        self.write("day/notes.txt", "not data")
        self.assertEqual([t.id for t in load_traces("day")[0]], ["1", "2"])

    def test_named_fields(self):
        self.write("odd.jsonl", [{"foo": "x", "bar": {"deep": "y"}}])
        traces, _ = load_traces("odd.jsonl", query_field="foo", response_field="bar.deep")
        self.assertEqual((traces[0].query, traces[0].response), ("x", "y"))

    def test_columns_are_told_apart_by_their_names(self):
        """(header, what is read as the question, what is read as the answer, whether it says so)"""
        for header, query, response, said in (
                ("customer_message,bot_reply", "a", "b", True), ("Question,Answer,User", "a", "b", False), ("Input,Output", "a", "b", False),
                ("userMessage,modelResponse", "a", "b", True), ("User,Reply", "a", "b", True), ("Message,Reply", "a", "b", True),
                ("question_text,Expected Answer,Final Answer", "a", "c", True), ("customer_message,bot_input,bot_output", "a", "c", True),
                ("customer_text,response_model", "a", "", True), ("Question,Answer A,Answer B", "a", "", False), ("system_prompt,user_prompt,ai_response", "b", "c", True)):
            with self.subTest(header):
                self.write("sheet.csv", header + "\n" + "a,b,c"[:2 * header.count(",") + 1] + "\n")
                traces, notes = load_traces("sheet.csv")
                self.assertEqual((traces[0].query, traces[0].response), (query, response))
                self.assertEqual(any(n.startswith("read ") for n in notes), said)
                self.assertEqual(any("no answers found" in n for n in notes), not response)

    def test_an_id_column_with_another_name(self):
        self.write("tickets.csv", "Ticket ID,question,answer\n7,A?,a\n8,B?,b\n")
        self.assertEqual([t.id for t in load_traces("tickets.csv")[0]], ["7", "8"])
        self.write("people.csv", "Email ID,question,answer\nx@example.com,A?,a\ny@example.com,B?,b\n")  # says who, not which row
        self.assertTrue(all(t.id.startswith("h-") for t in load_traces("people.csv")[0]))
        self.write("repeats.csv", "Ticket ID,question,answer\n7,A?,a\n7,B?,b\n")
        self.assertTrue(all(t.id.startswith("h-") for t in load_traces("repeats.csv")[0]))

    def test_rows_without_an_id_keep_theirs_when_exported_again(self):
        self.write("one.csv", "question,answer\nA?,a\nB?,b\n")
        self.write("two.csv", "question,answer\nNew?,n\nB?,b\nA?,a\n")
        one, two = ({t.query: t.id for t in load_traces(f)[0]} for f in ("one.csv", "two.csv"))
        self.assertEqual((one["A?"], one["B?"]), (two["A?"], two["B?"]))

    def test_repeated_ids_are_renamed_and_said(self):
        self.write("twice.jsonl", [{"id": "a", "query": "q", "response": str(i)} for i in range(3)])
        traces, notes = load_traces("twice.jsonl")
        self.assertEqual([t.id for t in traces], ["a", "a#2", "a#3"])
        self.assertIn("already in use", notes[0])

    def test_a_sample_is_the_same_every_time(self):
        self.write("many.jsonl", [{"id": str(i), "query": "q", "response": "r"} for i in range(500)])
        traces, _ = load_traces("many.jsonl")
        first = [t.id for t in sample(traces, 100)]
        self.assertEqual(len(first), 100)
        self.assertEqual(first, [t.id for t in sample(traces, 100)])
        self.assertNotEqual(first, [str(i) for i in range(100)])


class Problems(Case):
    def fails(self, name, content, *parts):
        with self.subTest(name), self.assertRaises(InputError) as caught:
            load_traces(str(self.write(name, content)))
        for part in parts:
            self.assertIn(part, str(caught.exception))

    def test_messages_say_what_to_do(self):
        self.fails("bad.jsonl", '{"id":"a","query":"q","response":"r"}\n{oops}\n', "bad.jsonl:2", "not valid JSON")
        self.fails("empty.jsonl", "\n", "the file is empty")
        self.fails("list.json", "[1, 2]", "row 1 is int")
        self.fails("mystery.jsonl", J({"foo": 1, "bar": 2}), "--query-field", "bar, foo")
        with self.assertRaises(InputError) as caught:
            load_traces("missing.jsonl")
        self.assertIn("no such file", str(caught.exception))
        self.write("t.parquet", "").write_bytes(b"PAR1\x15\x04\xff\xfe")
        with self.assertRaises(InputError) as caught:
            load_traces("t.parquet")
        self.assertIn("Parquet", str(caught.exception))


class Convert(Case):
    def test_writes_rows_the_starters_read(self):
        self.write("export.csv", "question,answer,label\nA?,a,pass\nB?,b,FAIL\n")
        self.cli("convert", "export.csv", "-o", "traces.jsonl")
        self.assertEqual([(r["query"], r["response"], r["label"]) for r in self.rows("traces.jsonl")], [("A?", "a", "PASS"), ("B?", "b", "FAIL")])

    def converted(self, name, content, *flags):
        done = self.cli("convert", str(self.write(name, content if isinstance(content, str) else J(content) + "\n")), *flags)
        return json.loads(done.out.splitlines()[0]), done.err

    def test_keeps_what_the_answer_was_based_on(self):
        """The starters' judge reads `context`, so a RAG export has to bring it along whatever its name was."""
        for name, row, context in (("LangSmith", {"inputs": {"question": "Q", "context": "doc"}, "outputs": {"answer": "A"}}, "doc"),
                                   ("Ragas", {"user_input": "Q", "response": "A", "retrieved_contexts": ["c1", "c2"]}, ["c1", "c2"]),
                                   ("DeepEval", {"input": "Q", "actual_output": "A", "retrieval_context": ["c1"]}, ["c1"]),
                                   ("LangChain", {"question": "Q", "answer": "A", "source_documents": [{"page_content": "c1", "metadata": {"p": 1}}]}, ["c1"])):
            with self.subTest(name):
                self.assertEqual(self.converted("rag.jsonl", {"id": "1", **row})[0]["context"], context)

    def test_keeps_what_an_agent_did(self):
        row, _ = self.converted("otel.json", OTEL)
        self.assertEqual(row["tool_calls"], [{"name": "get_weather", "args": {"location": "Paris"}}])
        self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant", "tool", "assistant"])
        self.write("again.jsonl", [row])  # reading the converted file gives the same conversation
        again = load_traces("again.jsonl")[0][0]
        self.assertEqual((again.response, again.messages), (load_traces("otel.json")[0][0].response, load_traces("otel.json")[0][0].messages))
        self.assertEqual(self.converted("names.jsonl", {"id": "1", "query": "q", "response": "r", "tool_calls": ["lookup"]})[0]["tool_calls"], [{"name": "lookup"}])

    def test_other_fields_are_left_out_and_named(self):
        rows = [{"id": str(i), "question": f"Q{i % 3}", "answer": "A", "email": f"{i}@example.com", "channel": "web" if i % 2 else "app"} for i in range(9)]
        content = "".join(J(r) + "\n" for r in rows)
        row, err = self.converted("logs.jsonl", content)
        self.assertEqual(set(row), {"id", "query", "response"})
        self.assertIn("left out email, channel. To compare groups later, keep the field that names them: --keep channel", err)
        self.assertIn("9 traces (3 different questions)", err)
        row, err = self.converted("logs.jsonl", content, "--keep", "channel")
        self.assertEqual((row["channel"], "email" in row), ("app", False))
        self.assertIn("no field named nope", self.cli("convert", "logs.jsonl", "--keep", "nope", code=2).err)

    def test_never_overwrites_its_input(self):
        path = self.write("t.jsonl", [{"id": "1", "query": "q", "response": "r"}])
        before = path.read_bytes()
        self.assertIn("overwrite the input", self.cli("convert", "t.jsonl", "-o", "t.jsonl", code=2).err)
        self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
