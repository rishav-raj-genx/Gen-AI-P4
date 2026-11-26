/**
 * Express authentication & webhook signature middleware.
 */

const crypto = require("crypto");

const DEFAULT_TOLERANCE_SECONDS = 300;

/**
 * Verifies an incoming webhook HMAC-SHA256 signature.
 * @param {Buffer} rawBody
 * @param {string} signatureHeader
 * @param {string} secret
 * @returns {boolean}
 */
function verifyWebhookSignature(rawBody, signatureHeader, secret) {
  if (!signatureHeader || !secret) {
    throw new Error("AUTH_MISSING_SIGNATURE: Missing signature header or secret.");
  }

  const parsed = Object.fromEntries(
    signatureHeader.split(",").map((pair) => {
      const [k, v] = pair.split("=");
      return [k?.trim(), v?.trim()];
    })
  );

  const timestamp = Number(parsed.t);
  const providedSig = parsed.v1;

  if (!Number.isFinite(timestamp) || !providedSig) {
    throw new Error("AUTH_MALFORMED_SIGNATURE: Expected t=<ts>,v1=<sig>.");
  }

  const nowSeconds = Math.floor(Date.now() / 1000);
  if (Math.abs(nowSeconds - timestamp) > DEFAULT_TOLERANCE_SECONDS) {
    throw new Error("AUTH_EXPIRED_SIGNATURE: Timestamp outside tolerance window.");
  }

  const signedPayload = `${timestamp}.${rawBody.toString("utf8")}`;
  const expectedSig = crypto
    .createHmac("sha256", secret)
    .update(signedPayload)
    .digest("hex");

  const expectedBuf = Buffer.from(expectedSig, "hex");
  const providedBuf = Buffer.from(providedSig, "hex");

  if (
    expectedBuf.length !== providedBuf.length ||
    !crypto.timingSafeEqual(expectedBuf, providedBuf)
  ) {
    throw new Error("AUTH_INVALID_SIGNATURE: HMAC digest mismatch.");
  }

  return true;
}

/**
 * Express middleware enforcing bearer token and optional webhook signature checks.
 */
function authMiddleware(req, res, next) {
  try {
    const authHeader = req.headers["authorization"];
    if (!authHeader || !authHeader.startsWith("Bearer ")) {
      return res.status(401).json({
        error: "UNAUTHORIZED",
        message: "Missing or invalid Bearer token.",
      });
    }

    const token = authHeader.slice("Bearer ".length).trim();
    if (!token) {
      return res.status(401).json({
        error: "UNAUTHORIZED",
        message: "Empty Bearer token.",
      });
    }

    req.authToken = token;
    return next();
  } catch (err) {
    return res.status(500).json({
      error: "AUTH_INTERNAL_ERROR",
      message: err.message || "Unexpected authentication failure.",
    });
  }
}

module.exports = {
  authMiddleware,
  verifyWebhookSignature,
};
