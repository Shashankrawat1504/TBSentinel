import React, { useCallback, useEffect, useState } from 'react'
import { useDropzone, FileRejection } from 'react-dropzone'
import { UploadCloud, FileImage, X, AlertCircle, Eye } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

interface ImageDropzoneProps {
  onFileSelect: (file: File | null) => void
  disabled?: boolean
  selectedFile: File | null
}

const MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024 // 20 MB

export const ImageDropzone: React.FC<ImageDropzoneProps> = ({
  onFileSelect,
  disabled = false,
  selectedFile,
}) => {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  useEffect(() => {
    if (selectedFile) {
      const url = URL.createObjectURL(selectedFile)
      setPreviewUrl(url)
      return () => URL.revokeObjectURL(url)
    } else {
      setPreviewUrl(null)
    }
  }, [selectedFile])

  const onDrop = useCallback(
    (acceptedFiles: File[], fileRejections: FileRejection[]) => {
      setErrorMessage(null)

      if (fileRejections.length > 0) {
        const rejection = fileRejections[0]
        if (rejection.errors.some((e) => e.code === 'file-too-large')) {
          setErrorMessage('File exceeds the 20 MB size limit.')
        } else if (rejection.errors.some((e) => e.code === 'file-invalid-type')) {
          setErrorMessage('Unsupported file format. Please upload a JPEG or PNG radiograph.')
        } else {
          setErrorMessage(rejection.errors[0]?.message || 'Invalid file.')
        }
        return
      }

      if (acceptedFiles.length > 0) {
        onFileSelect(acceptedFiles[0])
      }
    },
    [onFileSelect]
  )

  const { getRootProps, getInputProps, isDragActive, isDragReject } = useDropzone({
    onDrop,
    accept: {
      'image/jpeg': ['.jpeg', '.jpg'],
      'image/png': ['.png'],
      'image/webp': ['.webp'],
    },
    maxSize: MAX_FILE_SIZE_BYTES,
    maxFiles: 1,
    disabled: disabled || !!selectedFile,
  })

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024 * 1024) {
      return `${(bytes / 1024).toFixed(1)} KB`
    }
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
  }

  const handleClear = (e: React.MouseEvent) => {
    e.stopPropagation()
    onFileSelect(null)
    setErrorMessage(null)
  }

  return (
    <div className="space-y-3">
      {!selectedFile ? (
        <div
          {...getRootProps()}
          className={cn(
            'border-2 border-dashed rounded-xl p-8 transition-all duration-200 cursor-pointer flex flex-col items-center justify-center text-center select-none',
            isDragActive && !isDragReject && 'border-cyan-500 bg-cyan-50/50 dark:bg-cyan-950/20 scale-[0.99]',
            isDragReject && 'border-destructive bg-destructive/5',
            !isDragActive && 'border-border bg-card hover:border-cyan-500/60 hover:bg-muted/30',
            disabled && 'opacity-50 cursor-not-allowed'
          )}
        >
          <input {...getInputProps()} />
          <div className="size-12 rounded-xl bg-cyan-500/10 text-cyan-600 flex items-center justify-center mb-3">
            <UploadCloud className="size-6" />
          </div>
          <h4 className="text-sm font-semibold text-foreground">
            {isDragActive
              ? isDragReject
                ? 'Invalid file format'
                : 'Drop Chest Radiograph here'
              : 'Upload Chest X-Ray (CXR)'}
          </h4>
          <p className="text-xs text-muted-foreground mt-1 max-w-xs">
            Drag & drop DICOM export, PNG, or JPEG image, or click to browse from local workstation.
          </p>
          <div className="mt-3 flex items-center gap-2 text-[11px] font-mono text-muted-foreground/80">
            <span>Max: 20 MB</span>
            <span>•</span>
            <span>Supports: JPG, PNG, WEBP</span>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-border bg-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="size-8 rounded-lg bg-cyan-500/10 text-cyan-600 flex items-center justify-center">
                <FileImage className="size-4" />
              </div>
              <div>
                <p className="text-xs font-semibold text-foreground truncate max-w-[200px] md:max-w-[280px]">
                  {selectedFile.name}
                </p>
                <p className="text-[11px] text-muted-foreground font-mono">
                  {formatFileSize(selectedFile.size)} • {selectedFile.type || 'image/jpeg'}
                </p>
              </div>
            </div>

            {!disabled && (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                onClick={handleClear}
                className="h-8 text-xs text-muted-foreground hover:text-destructive"
              >
                <X className="size-3.5 mr-1" />
                Remove
              </Button>
            )}
          </div>

          {/* Preview Image Frame */}
          {previewUrl && (
            <div className="relative rounded-lg overflow-hidden border border-border bg-black/90 aspect-square max-h-[320px] flex items-center justify-center group">
              <img
                src={previewUrl}
                alt="Selected Chest Radiograph"
                className="max-h-full max-w-full object-contain"
              />
              <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center pointer-events-none">
                <span className="text-white text-xs font-medium flex items-center gap-1.5 bg-black/60 px-3 py-1.5 rounded-full backdrop-blur">
                  <Eye className="size-3.5" />
                  Pre-inference preview
                </span>
              </div>
            </div>
          )}
        </div>
      )}

      {errorMessage && (
        <div className="p-2.5 rounded-lg bg-destructive/10 border border-destructive/20 text-destructive text-xs flex items-center gap-2">
          <AlertCircle className="size-4 shrink-0" />
          <span>{errorMessage}</span>
        </div>
      )}
    </div>
  )
}

