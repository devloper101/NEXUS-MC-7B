# Dataset format and provenance

Use plain UTF-8 `.txt` files for pretraining. Prefer original, licensed, versioned documentation and content created specifically for this project.

For every source, maintain a manifest with:
- `source_id`
- `title`
- `source_url`
- `creator`
- `license`
- `permission_or_basis`
- `retrieved_at`
- `minecraft_edition`
- `minecraft_version`
- `content_hash`
- `notes`

For SFT, use JSONL:
```json
{"instruction":"Explain the role of a redstone repeater.","input":"Minecraft Java 1.xx","output":"A repeater ..."}
```

Quality requirements:
- Include version and edition where relevant.
- Preserve uncertainty and edge cases.
- Avoid fabricated recipes or mechanics.
- Deduplicate near-identical examples.
- Split train/validation/test by source, not random adjacent chunks, to reduce leakage.
- Keep evaluation questions out of training data.
