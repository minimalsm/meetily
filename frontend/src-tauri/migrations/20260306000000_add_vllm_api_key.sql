-- Add dedicated vLLM API key column to transcript_settings
ALTER TABLE transcript_settings ADD COLUMN vllmApiKey TEXT;
