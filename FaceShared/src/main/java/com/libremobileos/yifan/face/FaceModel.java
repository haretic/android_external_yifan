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

import android.content.res.AssetFileDescriptor;
import android.content.res.AssetManager;
import android.graphics.Bitmap;

import com.libremobileos.yifan.util.GpuDelegateFactory;

import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.nnapi.NnApiDelegate;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.HashMap;
import java.util.Map;

/** A TFLite model that takes one square picture, as floats from 0 to 255. Not thread safe. */
/* package-private */ final class FaceModel {
    private static final String SYSTEM_MODEL_DIR = "/system/etc/face";

    private final Interpreter interpreter;
    private final int inputSize;
    private final boolean bgr;
    private final int[] pixels;
    private final FloatBuffer input;
    private final String[] outputNames;
    private final FloatBuffer[] outputs;
    private final Map<Integer, Object> outputMap = new HashMap<>();

    /* package-private */ FaceModel(
            AssetManager assets,
            String filename,
            int inputSize,
            boolean bgr,
            boolean hwAcceleration,
            boolean enhancedHwAcceleration,
            int numThreads)
            throws IOException {
        this.inputSize = inputSize;
        this.bgr = bgr;

        final Interpreter.Options options = new Interpreter.Options();
        options.setNumThreads(numThreads);
        if (!hwAcceleration && enhancedHwAcceleration) {
            final XnnpackDelegate xnnpack = XnnpackDelegate.createOrNull(numThreads);
            if (xnnpack != null) options.addDelegate(xnnpack);
        }
        if (hwAcceleration) {
            if (enhancedHwAcceleration) {
                options.addDelegate(new NnApiDelegate());
            } else {
                options.addDelegate(GpuDelegateFactory.get());
            }
        }
        interpreter = new Interpreter(load(assets, filename), options);
        interpreter.allocateTensors();

        pixels = new int[inputSize * inputSize];
        input = floats(pixels.length * 3);
        final int count = interpreter.getOutputTensorCount();
        outputNames = new String[count];
        outputs = new FloatBuffer[count];
        for (int i = 0; i < count; i++) {
            outputNames[i] = interpreter.getOutputTensor(i).name();
            outputs[i] = floats(interpreter.getOutputTensor(i).numElements());
            outputMap.put(i, outputs[i]);
        }
    }

    /* package-private */ void run(Bitmap picture) {
        picture.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize);
        input.clear();
        for (int p : pixels) {
            final int r = (p >> 16) & 0xff;
            final int b = p & 0xff;
            input.put(bgr ? b : r);
            input.put((p >> 8) & 0xff);
            input.put(bgr ? r : b);
        }
        input.rewind();
        for (FloatBuffer output : outputs) output.clear();
        interpreter.runForMultipleInputsOutputs(new Object[] {input}, outputMap);
    }

    /** What the last run put out, by a part of the output's name. */
    /* package-private */ float[] output(String name) {
        for (int i = 0; i < outputs.length; i++) {
            final int at = outputNames[i].indexOf(name);
            if (at < 0) continue;
            // cls_3 must not find cls_32.
            final int end = at + name.length();
            if (end < outputNames[i].length() && Character.isDigit(outputNames[i].charAt(end))) {
                continue;
            }
            return output(i);
        }
        throw new IllegalStateException("The model has no output " + name);
    }

    /* package-private */ float[] output(int index) {
        final float[] values = new float[outputs[index].capacity()];
        outputs[index].rewind();
        outputs[index].get(values);
        return values;
    }

    private static FloatBuffer floats(int count) {
        return ByteBuffer.allocateDirect(4 * count).order(ByteOrder.nativeOrder()).asFloatBuffer();
    }

    private static MappedByteBuffer load(AssetManager assets, String filename) throws IOException {
        if (assets != null) {
            try (AssetFileDescriptor fd = assets.openFd(filename);
                    FileInputStream in = new FileInputStream(fd.getFileDescriptor())) {
                return in.getChannel()
                        .map(
                                FileChannel.MapMode.READ_ONLY,
                                fd.getStartOffset(),
                                fd.getDeclaredLength());
            } catch (IOException e) {
                // Not packed with the app: it is part of the system then.
            }
        }
        try (FileInputStream in = new FileInputStream(new File(SYSTEM_MODEL_DIR, filename))) {
            final FileChannel channel = in.getChannel();
            return channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size());
        }
    }
}
