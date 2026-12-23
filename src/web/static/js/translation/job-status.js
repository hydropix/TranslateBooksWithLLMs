/**
 * Terminal payload of a job read over HTTP (GET /api/translation/<id>), for the
 * paths that missed the live event. Uses the same field names as that event, so
 * handleTranslationUpdate and the completion card treat both alike.
 *
 * Imports nothing: both the tracker and the lifecycle manager use it.
 */

/**
 * @param {string} translationId
 * @param {Object} data - Status response
 * @returns {Object} Payload for handleTranslationUpdate
 */
export function buildTerminalPayload(translationId, data) {
    const config = data.config || {};
    const path = data.output_filepath || '';
    const fields = {
        output_filename: config.output_filename,
        output_dir: path.slice(0, Math.max(0, path.lastIndexOf('/'), path.lastIndexOf('\\'))),
        file_type: config.file_type,
        source_encoding: config.source_encoding,
        model: config.model,
        llm_provider: config.llm_provider,
        llm_api_endpoint: config.llm_api_endpoint,
        stats: data.stats,
        error: data.error,
        error_code: data.error_code,
    };
    return {
        translation_id: translationId,
        status: data.status,
        result: data.result_preview || `[${data.status}]`,
        // Absent values are left out, as in the live event.
        ...Object.fromEntries(Object.entries(fields).filter(([, value]) => value)),
    };
}
