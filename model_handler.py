import tensorflow as tf
from tensorflow.keras.models import load_model
import streamlit as st

class ModelHandler:
    @staticmethod
    def dice_coef(y_true, y_pred, smooth=1e-6):
        y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
        y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
        intersection = tf.reduce_sum(y_true_f * y_pred_f)
        return (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

    @staticmethod
    def dice_loss(y_true, y_pred):
        return 1 - ModelHandler.dice_coef(y_true, y_pred)

    @staticmethod
    def jaccard_index(y_true, y_pred, smooth=100):
        y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
        y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
        intersection = tf.reduce_sum(y_true_f * y_pred_f)
        total = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
        return (intersection + smooth) / (total + smooth)

    @st.cache_resource
    def load_segmentation_model(_self, path):
        """
        Loads the saved Keras model with its custom objects.
        Menggunakan st.cache_resource agar model tidak di-reload setiap interaksi.
        """
        custom_objects = {
            'dice_loss': ModelHandler.dice_loss,
            'dice_coef': ModelHandler.dice_coef,
            'jaccard_index': ModelHandler.jaccard_index
        }
        try:
            # Karena ini method instance, kita perlu hati-hati dengan caching.
            # Namun karena logic custom_objects statis, ini aman.
            model = load_model(path, custom_objects=custom_objects)
            return model
        except Exception as e:
            st.error(f"Error loading model from {path}: {e}")
            return None