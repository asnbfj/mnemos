import { type ClientIdentity, PI_ATTRIBUTION } from "@earendil-works/pi-ai";
import type { GoogleAiUltraClient } from "@earendil-works/pi-ai/providers/google-ai-ultra";
import { VERSION } from "../config.ts";

/**
 * This app's Google `Desktop app` OAuth client for the Google AI Ultra plan, if configured.
 *
 * Google approves each app's client separately and does not allow one app to use another's, so Mnemos ships none.
 * Register a `Desktop app` client in Google Cloud Console and expose it through environment variables:
 *
 *   MNEMOS_GOOGLE_OAUTH_CLIENT_ID=<client id>
 *   MNEMOS_GOOGLE_OAUTH_CLIENT_SECRET=<client secret>
 *
 * An installed app's secret cannot be kept secret (RFC 8252 8.5) and Google treats it as non-confidential;
 * loopback redirect, PKCE and DPoP protect the user's sign-in. When either variable is unset the
 * `google-interactions` provider is not registered and the Ultra plan is simply unavailable.
 */
export function resolveGoogleAiUltraClient(): GoogleAiUltraClient | undefined {
	const clientId = process.env.MNEMOS_GOOGLE_OAUTH_CLIENT_ID?.trim();
	const clientSecret = process.env.MNEMOS_GOOGLE_OAUTH_CLIENT_SECRET?.trim();
	if (!clientId || !clientSecret) return undefined;
	return { clientId, clientSecret };
}

/**
 * How pi's requests identify it to providers: a detailed `User-Agent` with pi's version, and attribution to pi as a
 * CLI agent.
 */
export function getClientIdentity(): ClientIdentity {
	return {
		userAgent: "detailed",
		version: VERSION,
		client: "pi-coding-agent",
		attribution: PI_ATTRIBUTION,
	};
}
