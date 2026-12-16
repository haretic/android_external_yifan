/*
 * Copyright 2023 LibreMobileOS
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.libremobileos.yifan.face;

import android.content.Context;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.Log;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Finds faces, and their eyes, nose and mouth, in a {@link Bitmap} with YuNet. */
public class FaceDetector {
    private static final String MODEL_FILE = "face-detect-yunet.tflite";
    private static final int INPUT_SIZE = 320;
    private static final int[] STRIDES = {8, 16, 32};

    private final AssetManager am;
    private final boolean hwAcceleration, enhancedHwAcceleration;
    private final int numThreads;
    private final float minConfidence;
    private final Bitmap scaled =
            Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888);
    private final Canvas canvas = new Canvas(scaled);
    private final Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private FaceModel model;

    /** An immutable result returned by a {@link FaceDetector} describing what was recognized. */
    public static class Face {
        // A unique identifier for what has been recognized. Specific to the class, not the instance
        // of
        // the object.
        private final String id;

        private final Float confidence;

        private final RectF location;

        // Eyes, nose and corners of the mouth, where the location is.
        private final float[] points;

        /* package-private */ Face(
                final String id,
                final Float confidence,
                final RectF location,
                final float[] points) {
            this.id = id;
            this.confidence = confidence;
            this.location = location;
            this.points = points;
        }

        /* package-private */ String getId() {
            return id;
        }

        /**
         * A score for how good the detection is relative to others.
         *
         * @return Sortable score, higher is better. Min: 0f Max: 1.0f
         */
        public Float getConfidence() {
            return confidence;
        }

        /**
         * Optional location within the source image for the location of the recognized object.
         *
         * @return {@link RectF} containing location on input image
         */
        public RectF getLocation() {
            return new RectF(location);
        }

        /* package-private */ float[] getPoints() {
            return points;
        }

        @Override
        public String toString() {
            String resultString = "";
            if (id != null) {
                resultString += "[" + id + "] ";
            }

            if (confidence != null) {
                resultString += String.format(Locale.US, "(%.1f%%) ", confidence * 100.0f);
            }

            if (location != null) {
                resultString += location + " ";
            }

            return resultString.trim();
        }
    }

    /**
     * Create {@link FaceDetector} instance.
     *
     * @param context Android {@link Context} object, may be in background.
     * @param minConfidence Minimum confidence to track a detection, must be higher than 0.0f and
     *     smaller than 1.0f
     * @param hwAcceleration Enable hardware acceleration (NNAPI/GPU)
     * @param enhancedHwAcceleration if hwAcceleration is enabled, use NNAPI instead of GPU. if not,
     *     this toggles XNNPACK
     * @param numThreads How many threads to use, if running on CPU or with XNNPACK
     * @return {@link FaceDetector} instance.
     */
    public static FaceDetector create(
            Context context,
            float minConfidence,
            boolean hwAcceleration,
            boolean enhancedHwAcceleration,
            int numThreads) {
        return new FaceDetector(
                context != null ? context.getAssets() : null,
                minConfidence,
                hwAcceleration,
                enhancedHwAcceleration,
                numThreads);
    }

    private FaceDetector(
            AssetManager am,
            float minConfidence,
            boolean hwAcceleration,
            boolean enhancedHwAcceleration,
            int numThreads) {
        this.am = am;
        this.minConfidence = minConfidence;
        this.hwAcceleration = hwAcceleration;
        this.enhancedHwAcceleration = enhancedHwAcceleration;
        this.numThreads = numThreads;
    }

    /**
     * Find the faces in a picture.
     *
     * @param input The {@link Bitmap} to process.
     * @param rotation How far the picture has to be turned clockwise to be upright, in degrees.
     * @return {@link List} of {@link Face}s, the surest first, where they are in the input; null if
     *     the model can't be loaded.
     */
    public List<Face> detectFaces(Bitmap input, int rotation) {
        try {
            if (model == null) {
                model =
                        new FaceModel(
                                am,
                                MODEL_FILE,
                                INPUT_SIZE,
                                true,
                                hwAcceleration,
                                enhancedHwAcceleration,
                                numThreads);
            }
        } catch (IOException e) {
            Log.e("FaceDetector", "Can't load the model", e);
            return null;
        }

        // Upright and as large as fits, without changing the face's shape.
        final Matrix toModel = new Matrix();
        toModel.postTranslate(-input.getWidth() / 2f, -input.getHeight() / 2f);
        toModel.postRotate(rotation);
        final float scale = INPUT_SIZE / (float) Math.max(input.getWidth(), input.getHeight());
        toModel.postScale(scale, scale);
        toModel.postTranslate(INPUT_SIZE / 2f, INPUT_SIZE / 2f);
        final Matrix toInput = new Matrix();
        toModel.invert(toInput);

        canvas.drawColor(0xff000000);
        canvas.drawBitmap(input, toModel, paint);
        model.run(scaled);

        final List<FaceMath.Detection> found = new ArrayList<>();
        for (int stride : STRIDES) {
            FaceMath.decode(
                    model.output("cls_" + stride),
                    model.output("obj_" + stride),
                    model.output("bbox_" + stride),
                    model.output("kps_" + stride),
                    INPUT_SIZE,
                    stride,
                    minConfidence,
                    found);
        }

        final List<Face> faces = new ArrayList<>();
        for (FaceMath.Detection d : FaceMath.suppress(found)) {
            final RectF location = new RectF(d.box[0], d.box[1], d.box[2], d.box[3]);
            toInput.mapRect(location);
            toInput.mapPoints(d.points);
            faces.add(new Face("" + faces.size(), d.score, location, d.points));
        }
        return faces;
    }
}
