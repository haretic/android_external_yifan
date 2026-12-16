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
import java.util.Locale;

/** Turns a face found by {@link FaceDetector} into numbers that can be compared, with SFace. */
public class FaceScanner {
    private static final String MODEL_FILE = "face-recognize-sface.tflite";
    private static final int INPUT_SIZE = 112;

    // Mean brightness of the face, from 0 to 255.
    private static final int TOO_DARK = 25, DARK = 50, BRIGHT = 205, TOO_BRIGHT = 230;

    private final AssetManager am;
    private final boolean hwAcceleration, enhancedHwAcceleration;
    private final int numThreads;
    private final Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private FaceModel model;

    /** An immutable result returned by a FaceDetector describing what was recognized. */
    public static class Face {
        // A unique identifier for what has been recognized. Specific to the class, not the instance
        // of
        // the object.
        private String id;

        private String title;

        private Float distance;

        private RectF location;

        private final Bitmap crop;

        private final float[] extra;

        /* package-private */ final int brightnessHint;

        /* package-private */ Face(
                final String id,
                final String title,
                final Float distance,
                final RectF location,
                final Bitmap crop,
                final float[] extra,
                final int brightnessHint) {
            this.id = id;
            this.title = title;
            this.distance = distance;
            this.location = location;
            this.crop = crop;
            this.extra = extra;
            this.brightnessHint = brightnessHint;
        }

        /* package-private */ String getId() {
            return id;
        }

        /**
         * Display name for the recognition.
         *
         * @return Title as {@link String}
         */
        public String getTitle() {
            return title;
        }

        /**
         * A score for how good the recognition is relative to others. Do not confuse with 3D
         * distance, this is entirely about recognition.
         *
         * @return Sortable score. Lower is better.
         */
        public Float getDistance() {
            return distance;
        }

        /**
         * Optional location within the source image for the location of the recognized object.
         *
         * @return {@link RectF} containing location on input image
         */
        public RectF getLocation() {
            return new RectF(location);
        }

        /**
         * Optional, source bitmap
         *
         * @return User-displayable {@link Bitmap} containing the cropped face
         */
        public Bitmap getCrop() {
            if (crop == null) return null;
            return Bitmap.createBitmap(crop);
        }

        /**
         * Optional, raw AI output
         *
         * @return Facial features encoded in float[]
         */
        public float[] getExtra() {
            return extra;
        }

        // add metadata from FaceDetector
        /* package-private */ void addData(String id, RectF location) {
            this.id = id;
            this.location = location;
        }

        /**
         * Add metadata obtainable after face recognition.
         *
         * @param title The new title (name) to store.
         * @param distance The new distance to store.
         */
        public void addRecognitionData(String title, float distance) {
            this.title = title;
            this.distance = distance;
        }

        /**
         * Test if the face has already been recognized (if {@link #addRecognitionData(String,
         * float)} has been called)
         *
         * @return equivalent of {@code getDistance() < Float.MAX_VALUE}
         */
        public boolean isRecognized() {
            return getDistance() < Float.MAX_VALUE;
        }

        @Override
        public String toString() {
            String resultString = "";
            if (id != null) {
                resultString += "[" + id + "] ";
            }

            if (title != null) {
                resultString += title + " ";
            }

            if (distance != null) {
                resultString += String.format(Locale.US, "(%.1f%%) ", distance * 100.0f);
            }

            if (location != null) {
                resultString += location + " ";
            }

            return resultString.trim();
        }

        /**
         * How well the face is lit.
         *
         * @return -1 if it can't be compared reliably, 0 if it isn't good enough to enroll, 1 if
         *     it's fine.
         */
        public int getBrightnessHint() {
            return brightnessHint;
        }

        /**
         * Static method to compare two {@link Face}s. Usually, one of the instance methods is used
         * though.
         *
         * @param me The {@link #getExtra() extra} from one face.
         * @param other The {@link #getExtra() extra} from the other face.
         * @return The {@link #getDistance() distance}, lower is better.
         * @see #compare(Face)
         * @see #compare(float[])
         */
        public static float compare(float[] me, float[] other) {
            final float[] emb = normalizeFloat(me);
            final float[] knownEmb = normalizeFloat(other);
            float distance = 0;
            for (int i = 0; i < emb.length; i++) {
                float diff = emb[i] - knownEmb[i];
                distance += diff * diff;
            }
            return (float) Math.sqrt(distance);
        }

        /**
         * Compare two {@link Face}s
         *
         * @param other The {@link #getExtra() extra} from the other face.
         * @return The {@link #getDistance() distance}, lower is better.
         * @see #compare(Face)
         * @see #compare(float[], float[])
         */
        public float compare(float[] other) {
            return compare(getExtra(), other);
        }

        /**
         * Compare two {@link Face}s
         *
         * @param other The other face.
         * @return The {@link #getDistance() distance}, lower is better.
         * @see #compare(float[])
         * @see #compare(float[], float[])
         */
        @SuppressWarnings("unused")
        public float compare(Face other) {
            return compare(other.getExtra());
        }

        private static float sumSquares(float[] data) {
            float ans = 0.0f;
            for (float datum : data) {
                ans += datum * datum;
            }
            return (ans);
        }

        private static float[] normalizeFloat(float[] emb) {
            float[] norm_out = new float[emb.length];
            double norm = Math.sqrt(sumSquares(emb));
            for (int i = 0; i < emb.length; i++) {
                norm_out[i] = (float) (emb[i] / norm);
            }
            return norm_out;
        }
    }

    /**
     * Create {@link FaceScanner} instance.
     *
     * @param context Android {@link Context} object, may be in background.
     * @param hwAcceleration Enable hardware acceleration (NNAPI/GPU)
     * @param enhancedHwAcceleration if hwAcceleration is enabled, use NNAPI instead of GPU. if not,
     *     this toggles XNNPACK
     * @param numThreads How many threads to use, if running on CPU or with XNNPACK
     * @return {@link FaceScanner} instance.
     */
    public static FaceScanner create(
            Context context,
            boolean hwAcceleration,
            boolean enhancedHwAcceleration,
            int numThreads) {
        return new FaceScanner(
                context != null ? context.getAssets() : null,
                hwAcceleration,
                enhancedHwAcceleration,
                numThreads);
    }

    private FaceScanner(
            AssetManager am,
            boolean hwAcceleration,
            boolean enhancedHwAcceleration,
            int numThreads) {
        this.am = am;
        this.hwAcceleration = hwAcceleration;
        this.enhancedHwAcceleration = enhancedHwAcceleration;
        this.numThreads = numThreads;
    }

    /**
     * Scan one face of a picture.
     *
     * @param input The {@link Bitmap} the face was found in.
     * @param found The face to scan.
     * @return {@link Face}, or null if it can't be scanned.
     */
    public Face scan(Bitmap input, FaceDetector.Face found) {
        try {
            if (model == null) {
                model =
                        new FaceModel(
                                am,
                                MODEL_FILE,
                                INPUT_SIZE,
                                false,
                                hwAcceleration,
                                enhancedHwAcceleration,
                                numThreads);
            }
        } catch (IOException e) {
            Log.e("FaceScanner", "Can't load the model", e);
            return null;
        }
        final float[] values = FaceMath.align(found.getPoints());
        if (values == null) return null;
        final Matrix align = new Matrix();
        align.setValues(values);

        final Bitmap aligned = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888);
        final Canvas canvas = new Canvas(aligned);
        canvas.drawColor(0xff000000);
        canvas.drawBitmap(input, align, paint);
        model.run(aligned);
        return new Face(
                found.getId(),
                "?",
                Float.MAX_VALUE,
                found.getLocation(),
                aligned,
                model.output(0),
                brightnessHint(aligned));
    }

    private static int brightnessHint(Bitmap face) {
        final int[] pixels = new int[INPUT_SIZE * INPUT_SIZE];
        face.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);
        long sum = 0;
        for (int p : pixels) {
            sum += 77 * ((p >> 16) & 0xff) + 150 * ((p >> 8) & 0xff) + 29 * (p & 0xff);
        }
        final long mean = sum / 256 / pixels.length;
        if (mean < TOO_DARK || mean > TOO_BRIGHT) return -1;
        return mean < DARK || mean > BRIGHT ? 0 : 1;
    }
}
