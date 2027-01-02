# Ask and check an answer

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Analyst</span>
<span class="lumen-chip">:material-forum-outline: Home · Chats · Explore</span>
</div>

<p class="lead">Ask questions in plain words, read every step and SQL query behind an answer, refine or rate the result, and start a question straight from an open dashboard.</p>

!!! note "Before you start"
    You are running a Lumen app with at least one configured model (`--agent-model` or `ai:` in `flowdash.yaml`). See [Install and run Lumen](../../get-started/install.md) or [Your first answer and dashboard](../../get-started/first-dashboard.md).

## Start from Home or from a dashboard

You can ask questions in two places:

- **Home** starts a private conversation saved under **Chats**. Data chips under the input show which sources or document collections are in scope; click a chip to narrow the question to one source or collection.
- **Explore** opens beside any dashboard or report. It answers against a scratch copy whose nodes follow the open dashboard and its filters, so asking never modifies the dashboard until you explicitly add a card.

## Read the steps and retries

Expand the step summary above an answer to see each tool call in plain words (`Looked at the tables`, `Used the metric ...`, `Ran a query to check the data`, `Ran a query`), its target and how long it took.

Lumen checks every SQL query against the connected source before running it. If the assistant names a missing table or column, Lumen refuses the query and returns a diagnostic hint. The failed step stays visible in red, marked **Retried in a later step, which succeeded.** once the follow-up query passes, so you can see both the mistake and the fix.

<figure class="lumen-figure" markdown>
![Expanded answer steps showing a refused SQL query marked Retried in a later step, followed by the succeeding query, SQL on the card link, Show model calls and Open the trace](../../assets/images/chat/answer-steps-light.webp#only-light){ .lumen-shot }
![Expanded answer steps showing a refused SQL query marked Retried in a later step, followed by the succeeding query, SQL on the card link, Show model calls and Open the trace](../../assets/images/chat/answer-steps-dark.webp#only-dark){ .lumen-shot }
<figcaption>Expanded steps show every tool call, timing and retried query alongside links to the SQL tab, model calls and trace.</figcaption>
</figure>

## Inspect the SQL, model calls and trace

Every answer card keeps the query that produced its rows:

- Switch the card from **Data** to **SQL** (or select **SQL on the card** in the step list) to read and copy the exact statement. Column headers on the **Data** tab use the short labels defined in your project's catalog.
- Select **Show model calls** in the step footer to inspect the model ID, call count and token usage for that turn.
- Select **Open the trace** to view the raw tool and model trace for debugging.

Live step lists, model calls and raw traces belong to the session that ran them. When you reopen a saved conversation from **Chats**, FlowDash restores the question, answer card, data and SQL without the transient trace.

## Refine an answer or follow up

If a filter, grouping or chart type is not quite right, select **Refine** in the answer card footer and describe the change. Lumen sends a targeted correction and keeps both the original and refined cards in the chat so you can compare them.

To keep exploring, type in **Ask a follow-up...** at the bottom of the chat. When a card is worth keeping, choose **Add to...** to place it on an existing dashboard or report, or select **Make a dashboard** in the top bar to turn the conversation into a new dashboard.

A headline number can come back as a KPI card, in a chat or in Explore. It stays in the answer until you add it to a dashboard or report. Asked while you edit a dashboard or report, Ask puts KPIs in the dashboard's top bar or in the report as blocks. Filter controls are added only when you edit a dashboard.

## Rate an answer

Each answer card in a saved chat includes thumbs-up, thumbs-down and flag (**This was wrong**) buttons in its footer so you can rate the result. Admins review ratings under **Admin > Feedback** without opening private chats; see FlowDash's [Review Feedback on Answers](https://panel-extensions.github.io/panel-flowdash/how-to/answer-feedback/) guide below for rating rules and eval exports.

## See also

- [Check a citation](check-a-citation.md) for verifying quoted passages from PDFs, text and Office documents.
- [Your first answer and dashboard](../../get-started/first-dashboard.md) for a walkthrough on the NYC flight operations example.

!!! flowdash "In FlowDash's docs"
    Answer feedback review, eval exports, Explore boundaries and agent limits are handled by FlowDash. See [Review Feedback on Answers](https://panel-extensions.github.io/panel-flowdash/how-to/answer-feedback/), [The Agent and Its Limits](https://panel-extensions.github.io/panel-flowdash/concepts/agent/) and [Enable the AI Agent](https://panel-extensions.github.io/panel-flowdash/how-to/enable-the-agent/).
