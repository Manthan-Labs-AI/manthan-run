/**
 * True only when the URL's host is Hugging Face (huggingface.co, hf.co, or a subdomain of either).
 * The download token is attached on this check, so it must compare the parsed hostname: a substring
 * match on the URL would also send the token to hosts such as `hf.co.example.org` or to any URL that
 * merely contains the name in its path or query.
 */
export function isHuggingFaceHost(url: string): boolean {
  let host: string;
  try {
    host = new URL(url).hostname.toLowerCase();
  } catch {
    return false;
  }
  return (
    host === "huggingface.co" ||
    host === "hf.co" ||
    host.endsWith(".huggingface.co") ||
    host.endsWith(".hf.co")
  );
}
