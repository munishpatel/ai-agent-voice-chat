---
doc_id: sso-integrations
title: SSO, SCIM and Integrations
category: technical
tiers: [business, enterprise]
version: 1.8
last_updated: 2026-08-25
---

# SSO, SCIM and Integrations

## Single sign-on
SSO using SAML 2.0 or OIDC is available on Business and Enterprise plans. Setup is done by a workspace Admin in Settings > Security > SSO. Supported identity providers include Okta, Microsoft Entra ID and Google Workspace. After SSO is enforced, members must sign in through the identity provider, and password sign-in is disabled except for the Owner as a recovery option.

## SCIM provisioning
SCIM user provisioning and automatic deprovisioning is available on Enterprise only. Users removed in the identity provider are deactivated in Brightwave within 15 minutes.

## Troubleshooting SSO
Common causes of failed SSO sign-ins are an incorrect ACS URL, a mismatch between the email in the identity provider and the Brightwave account, and clock drift of more than 5 minutes between systems. The Owner can disable SSO enforcement from a recovery link sent to the Owner email if all Admins are locked out.

## Native integrations
Brightwave integrates with Slack, Microsoft Teams, Google Drive, GitHub and Jira. Slack and GitHub integrations are available on all plans. Teams, Google Drive and Jira integrations require Pro or above. Integrations are connected by Admins from Settings > Integrations.

## Third-party issues
Problems that originate inside a third-party product, such as a Slack outage or a Jira permission error, are outside Brightwave's control. The agent can explain how the Brightwave side is configured but cannot troubleshoot the third-party tool.
