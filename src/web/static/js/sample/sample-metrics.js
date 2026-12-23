/** Metrics of one sample cell, shared by the Sample tab and the quick test. */

function formatLatency(ms) {
    return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function formatCost(cost) {
    return cost < 0.0001 ? '$<0.0001' : `$${cost.toFixed(4)}`;
}

/**
 * @param {Object} metrics - Latency, token, cost and length figures of a cell
 * @returns {string} Unescaped text ("⏱ 1.20 s · ⇄ 90/110 · ..."); absent figures are left out
 */
export function metricsText(metrics) {
    const parts = [];
    if (metrics.latency_ms != null) parts.push(`⏱ ${formatLatency(metrics.latency_ms)}`);
    if (metrics.prompt_tokens != null || metrics.completion_tokens != null) {
        parts.push(`⇄ ${metrics.prompt_tokens || 0}/${metrics.completion_tokens || 0}`);
    }
    if (metrics.cost_usd != null) parts.push(formatCost(metrics.cost_usd));
    if (metrics.length_ratio != null) parts.push(`× ${metrics.length_ratio}`);
    return parts.join(' · ');
}
