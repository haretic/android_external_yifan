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

import java.util.ArrayList;
import java.util.List;

/** The arithmetic around YuNet and SFace. Nothing from Android in here, so it can be tested anywhere. */
/* package-private */ final class FaceMath {
    /** Where SFace expects the eyes, the nose and the corners of the mouth in its 112x112 input. */
    private static final float[] SFACE_POINTS = {
        38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f, 71.7366f, 41.5493f, 92.3655f, 70.7299f,
        92.2041f
    };

    private static final float MAX_OVERLAP = 0.3f;

    private FaceMath() {}

    /* package-private */ static final class Detection {
        final float score;
        /** left, top, right, bottom */
        final float[] box;
        /** x and y of both eyes, the nose and both corners of the mouth */
        final float[] points;

        Detection(float score, float[] box, float[] points) {
            this.score = score;
            this.box = box;
            this.points = points;
        }
    }

    /** Adds the faces one of YuNet's three output grids found, in pixels of the model's input. */
    static void decode(
            float[] cls,
            float[] obj,
            float[] bbox,
            float[] kps,
            int inputSize,
            int stride,
            float minScore,
            List<Detection> out) {
        final int cells = inputSize / stride;
        for (int i = 0; i < cells * cells; i++) {
            final float score = (float) Math.sqrt(clamp(cls[i]) * clamp(obj[i]));
            if (!(score >= minScore)) continue;
            final int col = i % cells;
            final int row = i / cells;
            final float x = (col + bbox[4 * i]) * stride;
            final float y = (row + bbox[4 * i + 1]) * stride;
            final float w = (float) Math.exp(bbox[4 * i + 2]) * stride;
            final float h = (float) Math.exp(bbox[4 * i + 3]) * stride;
            final float[] points = new float[10];
            for (int p = 0; p < 5; p++) {
                points[2 * p] = (kps[10 * i + 2 * p] + col) * stride;
                points[2 * p + 1] = (kps[10 * i + 2 * p + 1] + row) * stride;
            }
            out.add(
                    new Detection(
                            score,
                            new float[] {x - w / 2, y - h / 2, x + w / 2, y + h / 2},
                            points));
        }
    }

    /** Keeps the best of every group of overlapping detections, best first. */
    static List<Detection> suppress(List<Detection> found) {
        final List<Detection> sorted = new ArrayList<>(found);
        sorted.sort((a, b) -> Float.compare(b.score, a.score));
        final List<Detection> kept = new ArrayList<>();
        for (Detection d : sorted) {
            boolean best = true;
            for (Detection k : kept) {
                if (overlap(d.box, k.box) >= MAX_OVERLAP) {
                    best = false;
                    break;
                }
            }
            if (best) kept.add(d);
        }
        return kept;
    }

    /**
     * The rotation, scale and shift that bring a face's five points closest to where SFace expects
     * them, as the values of an android.graphics.Matrix.
     */
    static float[] align(float[] points) {
        double sx = 0, sy = 0, dx = 0, dy = 0;
        for (int i = 0; i < 10; i += 2) {
            sx += points[i] / 5.0;
            sy += points[i + 1] / 5.0;
            dx += SFACE_POINTS[i] / 5.0;
            dy += SFACE_POINTS[i + 1] / 5.0;
        }
        double size = 0, cos = 0, sin = 0;
        for (int i = 0; i < 10; i += 2) {
            final double ax = points[i] - sx, ay = points[i + 1] - sy;
            final double bx = SFACE_POINTS[i] - dx, by = SFACE_POINTS[i + 1] - dy;
            size += ax * ax + ay * ay;
            cos += ax * bx + ay * by;
            sin += ax * by - ay * bx;
        }
        if (!(size > 0)) return null;
        cos /= size;
        sin /= size;
        return new float[] {
            (float) cos, (float) -sin, (float) (dx - cos * sx + sin * sy),
            (float) sin, (float) cos, (float) (dy - sin * sx - cos * sy),
            0, 0, 1
        };
    }

    private static float overlap(float[] a, float[] b) {
        final float w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
        final float h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
        if (w <= 0 || h <= 0) return 0;
        final float both = w * h;
        return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both);
    }

    private static float clamp(float v) {
        return Math.max(0, Math.min(1, v));
    }
}
