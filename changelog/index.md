# Changelog Index
`2.0.dev`: API-only multi-report dev release with a new `inference/reporting/` package.
Adds bundle-aware sync/stream API responses, terminal `bundle_completed` events, and structured provenance/confidence fields.
Preserves batch and evaluator compatibility through legacy `prediction` fields and strict fallback safety.
Ships expanded inference/evaluation regression coverage with 45 passing tests.
