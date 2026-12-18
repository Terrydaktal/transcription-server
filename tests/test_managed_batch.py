import asyncio
from unittest.mock import patch


def test_audio_pipeline_orders_windows_and_preserves_failures():
    from assistant_transcription import voice_batch as batch

    visits = []

    def prepare(item):
        if item == 2:
            return item, [], "bad clip", 0
        return item, [(n, bytes(width)) for n, width in enumerate((2, 7, 3) if item == 1 else (6,))], None, 0

    async def infer(windows, results):
        visits.append([len(wave) for _, _, wave in windows])
        for key, offset, wave in windows:
            results[key].update(language=str(offset), segments=[offset])

    with patch.object(batch, "prepare", prepare):
        response = asyncio.run(batch.process([1, 2, 3], 2, infer))
    assert visits == [[7, 6], [3, 2]]
    assert response["gpu_widths"] == [2, 2]
    assert response["results"][1] == {"language": "0", "segments": [0, 1, 2]}
    assert response["results"][2]["error"] == "bad clip"
    assert response["results"][3]["segments"] == [0]
