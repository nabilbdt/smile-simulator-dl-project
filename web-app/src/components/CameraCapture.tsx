"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { Camera, Upload } from "lucide-react";

interface CameraCaptureProps {
  isProcessing: boolean;
  onSelectBlob: (blob: Blob) => void;
}

export default function CameraCapture({
  isProcessing,
  onSelectBlob,
}: CameraCaptureProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraActive(false);
  }, []);

  useEffect(() => {
    return () => stopCamera();
  }, [stopCamera]);

  const startCamera = async () => {
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 1280 },
        },
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      }, 50);
    } catch {
      setCameraError("Camera unavailable — please upload a photo.");
    }
  };

  const capturePhoto = () => {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 1080;
    canvas.height = video.videoHeight || 1080;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (blob) {
          stopCamera();
          onSelectBlob(blob);
        }
      },
      "image/jpeg",
      0.95
    );
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      stopCamera();
      onSelectBlob(file);
      e.target.value = "";
    }
  };

  return (
    <div className="flex h-full min-h-0 w-full items-center justify-center">
      {cameraActive ? (
        <div className="relative h-full max-h-[calc(100dvh-130px)] w-full max-w-3xl overflow-hidden rounded-[28px] bg-[#0A1020] shadow-[0_20px_50px_rgba(10,16,32,0.14)]">
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className="h-full w-full object-cover -scale-x-100"
          />
          <svg
            viewBox="0 0 300 375"
            className="pointer-events-none absolute inset-0 h-full w-full"
          >
            <ellipse
              cx="150"
              cy="168"
              rx="78"
              ry="106"
              fill="none"
              stroke="rgba(244,247,251,0.7)"
              strokeWidth="1.4"
              strokeDasharray="6 5"
            />
            <ellipse
              cx="150"
              cy="220"
              rx="38"
              ry="16"
              fill="none"
              stroke="#2347E8"
              strokeWidth="2"
            />
          </svg>

          <div className="absolute inset-x-0 bottom-5 flex items-center justify-center gap-3 px-4">
            <button
              type="button"
              onClick={stopCamera}
              className="rounded-full bg-white/90 px-5 py-2.5 text-[13.5px] font-medium text-[#0A1020] backdrop-blur"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={isProcessing}
              onClick={capturePhoto}
              className="inline-flex items-center gap-2.5 rounded-full bg-[#2347E8] py-1.5 pl-2 pr-6 text-[14px] font-medium text-white shadow-lg"
            >
              <span className="flex h-8 w-8 items-center justify-center rounded-full bg-white text-[#2347E8]">
                <Camera className="h-4 w-4" />
              </span>
              <span>Capture Photo</span>
            </button>
          </div>
        </div>
      ) : (
        <div className="flex h-full max-h-[calc(100dvh-130px)] w-full max-w-4xl flex-col items-center justify-center rounded-[28px] border-2 border-dashed border-[#2347E8]/20 bg-[#F4F7FB] p-8 text-center">
          {cameraError && (
            <p className="font-mono-fact mb-4 text-[12px] text-[#2347E8]">
              {cameraError}
            </p>
          )}

          <div className="flex flex-wrap items-center justify-center gap-4">
            <button
              type="button"
              disabled={isProcessing}
              onClick={() => fileInputRef.current?.click()}
              className="group inline-flex items-center gap-3 rounded-full bg-[#2347E8] py-2 pl-2 pr-7 text-[15px] font-medium text-white shadow-[0_12px_28px_rgba(35,71,232,0.28)] transition hover:-translate-y-0.5 hover:bg-[#1B3AC7] disabled:opacity-50"
            >
              <span className="flex h-10 w-10 items-center justify-center rounded-full bg-white text-[#2347E8]">
                <Upload className="h-4 w-4" />
              </span>
              <span>Upload Photo</span>
            </button>

            <button
              type="button"
              disabled={isProcessing}
              onClick={startCamera}
              className="inline-flex items-center gap-3 rounded-full bg-white py-2 pl-2 pr-7 text-[15px] font-medium text-[#0A1020] shadow-[0_6px_18px_rgba(10,16,32,0.06)] ring-1 ring-[#0A1020]/10 transition hover:-translate-y-0.5 disabled:opacity-50"
            >
              <span className="flex h-10 w-10 items-center justify-center rounded-full bg-[#0A1020] text-[#F4F7FB]">
                <Camera className="h-4 w-4" />
              </span>
              <span>Open Camera</span>
            </button>
          </div>
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        onChange={handleFileUpload}
        className="hidden"
      />
    </div>
  );
}
