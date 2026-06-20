# Corpus schema (contract for batch-authored text corpora)

One JSON file per domain: `guidet/corpus/<domain>.json`. Validated by
`scripts/validate_corpus.py` - run it before declaring a file done.

```json
{
  "domain": "project_mgmt",
  "lang": "en",
  "entities": {
    "person": ["Maya Lindqvist", "Omar Reyes", "..."],        // >= 24, full names
    "org": ["Northwind Labs", "..."],                          // >= 12
    "product": ["sprint board", "roadmap", "..."],             // >= 16, lowercase noun phrases
    "project": ["Atlas migration", "Q3 launch", "..."]         // >= 12, Title-ish
  },
  "strings": {
    "headings":      ["Sprint overview", "..."],               // >= 40, 1-4 words, no period
    "body":          ["Your changes were saved automatically.", "..."],  // >= 120 full sentences, 5-16 words, end punctuation
    "buttons":       ["Assign to {name}", "Start sprint", "..."],        // >= 40, 1-3 words (+slots ok)
    "settings_rows": ["Email notifications", "..."],           // >= 30
    "table_headers": ["Assignee", "Due date", "..."],          // >= 24, 1-2 words
    "cell_values":   ["In review", "Blocked", "{name}", "..."],// >= 40, short
    "chat":          ["Can you take a look at {project} before standup?", "..."], // >= 60 natural messages
    "notifications": ["{name} commented on {project}.", "..."],// >= 40 sentences
    "errors_empty":  ["No tasks match this filter.", "..."],   // >= 24
    "placeholders":  ["Search tasks...", "..."]                // >= 16
  }
}
```

Rules (enforced by the validator):
- Allowed slots ONLY: `{name}` `{org}` `{product}` `{project}` `{num}` `{date}` `{email}`.
  The generator fills them from the per-screen World; never invent other slots.
- ASCII + common punctuation for lang=en; Cyrillic for lang=ru; Greek for lang=el.
- No real product/company trademarks (no Google/Slack/Jira/...). Invented names only.
- No duplicate strings within a category; <= 15% near-duplicates (same first 3 words).
- body/chat/notifications must be grammatical full sentences (capitalized, terminal
  punctuation for body/notifications; chat may be casual, punctuation optional).
- Lengths: every string <= 90 chars (it will be ellipsized to fit anyway).
- Tone: concrete and specific to the domain, like real software, never lorem-ipsum.

Localization files (`generic_ru.json`, `generic_el.json`) use the same schema with
`"domain": "generic"` and may have half the minimum counts; entities stay
locale-appropriate (Cyrillic names / Greek names); `cell_values` numbers stay Latin.
