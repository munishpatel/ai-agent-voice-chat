---
doc_id: api-rate-limits
title: API Access, Rate Limits and Quotas
category: technical
tiers: [free, pro, business, enterprise]
version: 2.2
last_updated: 2026-07-05
---

# API Access, Rate Limits and Quotas

## Rate limits by plan
Free allows 60 requests per minute and 5,000 requests per day. Pro allows 300 requests per minute and 100,000 per day. Business allows 1,000 requests per minute and 1,000,000 per day. Enterprise defaults to 5,000 requests per minute, with higher limits negotiable in the contract.

## Rate limit errors
When a limit is exceeded the API returns HTTP 429 with a Retry-After header giving the seconds to wait. Clients should use exponential backoff and must not retry immediately in a tight loop. Repeated violations over a sustained period may lead to temporary key suspension.

## API keys
API keys are created by workspace Admins in Settings > Developers. Keys are shown once at creation and cannot be retrieved later. If a key is exposed, it should be revoked immediately and replaced. Each workspace can have up to 10 active keys on Pro and 50 on Business and Enterprise.

## Webhooks
Webhooks are available on Pro and above. Failed deliveries are retried up to 5 times over 24 hours with exponential backoff. After 5 failures the endpoint is disabled and the workspace Admin is emailed.

## Requesting higher limits
Pro and Business customers cannot purchase temporary limit increases. Customers needing higher throughput should upgrade to a higher plan. Enterprise customers can request an increase through their customer success manager.
