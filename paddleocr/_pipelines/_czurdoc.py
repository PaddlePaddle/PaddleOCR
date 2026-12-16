"""Integrate CZUR with PaddleX's document preprocessing model factory."""
import threading

_LOCK = threading.Lock()


class _CzurDocPredictor:
    def __init__(self, config, device):
        from .._models.czurdoc_text_image_unwarping import CzurDocTextImageUnwarping

        if device is not None and ',' in device:
            raise ValueError('CzurDoc requires a single CPU or GPU device')
        device = device.replace('gpu', 'cuda') if device else 'cpu'
        self.predictor = CzurDocTextImageUnwarping(
            model_dir=config.get('model_dir'), device=device
        )

    def __call__(self, images, **kwargs):
        # PaddleX supplies BGR arrays and expects RGB doctr_img results.
        for image in images:
            yield {'doctr_img': self.predictor.predict(image[:, :, ::-1].copy())[0]['img']}

    def close(self):
        self.predictor.close()


def install_czurdoc_factory():
    """Extend only the document preprocessor factory; retain normal dispatch."""
    from paddlex.inference.pipelines.doc_preprocessor.pipeline import _DocPreprocessorPipeline

    with _LOCK:
        if getattr(_DocPreprocessorPipeline.create_model, '_czurdoc', False):
            return
        original = _DocPreprocessorPipeline.create_model

        def create_model(self, config, **kwargs):
            if config.get('model_name') == 'CzurDoc':
                return _CzurDocPredictor(config, self.device)
            return original(self, config, **kwargs)

        create_model._czurdoc = True
        _DocPreprocessorPipeline.create_model = create_model
