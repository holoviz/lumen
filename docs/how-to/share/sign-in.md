# Sign in and share

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-console: lumen serve</span>
</div>

<p class="lead">Turn on sign-in with basic auth for local trials or OAuth for teams, configure a persistent cookie secret and name your first admin.</p>

!!! note "Before you start"
    `lumen serve` forwards Panel's authentication and proxy flags directly to the server. Decide whether you are testing locally with basic auth or serving a team over HTTPS with an OAuth provider.

## Basic auth for trials and demos

For local demos or testing personas (such as `ana` and `victor` in `examples/flowdash/nyc_flights`), pass a JSON file mapping usernames to passwords with `--basic-auth` and sign cookies with `--cookie-secret` (or `PANEL_COOKIE_SECRET`):

```json title="demo_users.json"
{
  "ana": "ana-demo",
  "victor": "victor-demo"
}
```

```bash
export PANEL_COOKIE_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
lumen serve data/flights data/weather.db \
  --project flowdash.yaml \
  --basic-auth demo_users.json
```

Keep `PANEL_COOKIE_SECRET` stable across restarts so signed-in sessions stay valid. Do not commit real passwords in a JSON file; use OAuth for anything shared beyond a local trial.

## OAuth for teams

For team deployments, configure an OAuth or OpenID Connect provider (such as Google, GitHub, GitLab, Okta or Microsoft Entra ID). Generate a cookie secret and an encryption key once and pass them through environment variables shared by every server process:

```bash
export PANEL_OAUTH_KEY="<client-id>"
export PANEL_OAUTH_SECRET="<client-secret>"
export PANEL_COOKIE_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export PANEL_OAUTH_ENCRYPTION="$(python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())')"
export FLOWDASH_SECRET_KEY="$(python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())')"

lumen serve data/flights --project flowdash.yaml \
  --oauth-provider google \
  --oauth-redirect-uri "https://analytics.example.com/login" \
  --allow-websocket-origin analytics.example.com \
  --use-xheaders
```

- `--oauth-redirect-uri` must match the authorized redirect URI registered with your provider (`https://<host>/login`, or `https://<host>/<prefix>/login` when serving under `--prefix`).
- `--allow-websocket-origin` lists the public hostname browsers connect from.
- `--use-xheaders` trusts `X-Forwarded-For`, `X-Forwarded-Proto` and `X-Forwarded-Host` from your reverse proxy or cloud load balancer.
- `FLOWDASH_SECRET_KEY` encrypts credentials stored for Admin data sources and remote document connectors.

!!! warning "Hosted documents require OAuth"
    Signed-in document libraries (`documents:` in `flowdash.yaml`) require Panel OAuth with individual accounts and stable user IDs. Basic auth, shared passwords and admin links alone cannot grant access to a hosted document library or its PDF range endpoint.

## Name the first admin

Admins always get in and can invite people, assign roles, connect data sources and edit `access:` rules. Name the first admin in `flowdash.yaml` using the `auth:` prefix and the exact sign-in ID your provider returns (for Google, their email address):

```yaml title="flowdash.yaml"
general:
  admins: [auth:you@example.com]
```

Or pass a comma-separated list through the environment when the project file is shared across environments:

```bash
export FLOWDASH_ADMINS="you@example.com"
```

If no admin is named in `flowdash.yaml`, `FLOWDASH_ADMINS`, `permissions.admin_groups` or the user directory, `lumen serve` prints a one-time admin link at startup. Opening that link while signed in promotes your account and records it in `general.admins`.

## Share dashboards and invite people

Once sign-in is enabled, open **Admin > Users** to switch between **Anyone who signs in**, **Invited people only** and domain allowlists, and open **Share** on any dashboard or report to grant view or edit access to individuals or groups. To restrict underlying sources, tables, metrics and analyses, add `access:` rules as shown in [Control who sees which data](access-rules.md).

!!! flowdash "In FlowDash's docs"
    OAuth provider setup, user invitations, group claims and dashboard sharing roles are covered in FlowDash's docs. See [Sign In with Google and Invite People](https://panel-extensions.github.io/panel-flowdash/how-to/sign-in-and-invite/), [Manage Permissions](https://panel-extensions.github.io/panel-flowdash/how-to/manage-permissions/) and [Use Your Identity Provider's Groups](https://panel-extensions.github.io/panel-flowdash/how-to/identity-provider-groups/).
