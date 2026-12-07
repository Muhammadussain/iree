// Copyright 2024 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Codegen/Dialect/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/Encoding/Utils/Utils.h"
#include "iree/compiler/Dialect/LinalgExt/Utils/MatchUtils.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/InterleavedRange.h"
#include "llvm/ADT/SmallVector.h"           
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"

#define DEBUG_TYPE "iree-codegen-dialect-codegen-utils"

namespace mlir::iree_compiler::IREE::Codegen {

//===----------------------------------------------------------------------===//
// Relational operator and IOstream implementations for Layout Structs.
//===----------------------------------------------------------------------===//

bool operator==(TileSwizzle::Dim lhs, TileSwizzle::Dim rhs) {
  return !memcmp(&lhs, &rhs, sizeof lhs);
}

bool operator!=(TileSwizzle::Dim lhs, TileSwizzle::Dim rhs) {
  return !(lhs == rhs);
}

bool operator==(const TileSwizzle &lhs, const TileSwizzle &rhs) {
  return lhs.expandShape() == rhs.expandShape() &&
         lhs.permutation() == rhs.permutation();
}

bool operator!=(const TileSwizzle &lhs, const TileSwizzle &rhs) {
  return !(lhs == rhs);
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              TileSwizzle::Dim::Kind kind) {
  return os << convertSwizzleKindToString(kind);
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, TileSwizzle::Dim dim) {
  os << dim.size();
  if (dim.kind() == TileSwizzle::Dim::Kind::CrossThread &&
      dim.distributionFactor() != 1) {
    os << "*" << dim.distributionFactor();
  }
  if (dim.kind() == TileSwizzle::Dim::Kind::Internal &&
      dim.symbolicMultiplier() != TileSwizzle::Dim::SymbolicMultiplier::One) {
    os << "*" << convertSymbolicMultiplierToString(dim.symbolicMultiplier());
  }
  return os << "(" << dim.kind() << ")";
}

static llvm::raw_ostream &
operator<<(llvm::raw_ostream &os,
           const TileSwizzle::ExpandShapeDimVectorType &expandShapeDimVector) {
  return os << llvm::interleaved_array(expandShapeDimVector);
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const TileSwizzle &swizzle) {
  return os << "{expandShape = "
            << llvm::interleaved_array(swizzle.expandShape())
            << ", permutation = "
            << llvm::interleaved_array(swizzle.permutation()) << "}";
}

static llvm::raw_ostream &
operator<<(llvm::raw_ostream &os, const ScalableTileFlags &scalableTileFlags) {
  if (scalableTileFlags.empty()) {
    return os;
  }
  os << "scalableTiles = [";
  for (unsigned i = 0; i < scalableTileFlags.size(); ++i) {
    os << (scalableTileFlags[i] ? "true" : "false");
    if (i + 1 < scalableTileFlags.size()) {
      os << ", ";
    }
  }
  return os;
}

bool operator==(const MaterializeEncodingInfo &lhs,
                const MaterializeEncodingInfo &rhs) {
  return lhs.innerDimsPos == rhs.innerDimsPos &&
         lhs.innerTileSizes == rhs.innerTileSizes &&
         lhs.outerDimsPerm == rhs.outerDimsPerm && lhs.swizzle == rhs.swizzle &&
         lhs.scalableTiles == rhs.scalableTiles;
}

bool operator!=(const MaterializeEncodingInfo &lhs,
                const MaterializeEncodingInfo &rhs) {
  return !(lhs == rhs);
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                              const MaterializeEncodingInfo &encodingInfo) {
  os << "{innerDimsPos = [" << llvm::interleaved(encodingInfo.innerDimsPos)
     << "], innerTileSizes = ["
     << llvm::interleaved(encodingInfo.innerTileSizes) << "], outerDimsPerm = ["
     << llvm::interleaved(encodingInfo.outerDimsPerm);

  if (encodingInfo.swizzle) {
    os << "], swizzle = " << encodingInfo.swizzle.value();
  }
  if (encodingInfo.scalableTiles) {
    os << "], " << encodingInfo.scalableTiles.value();
  }
  os << "]}";
  return os;
}

//===----------------------------------------------------------------------===//
// Layout Utilities.
//===----------------------------------------------------------------------===//

std::string convertSwizzleKindToString(TileSwizzle::Dim::Kind kind) {
  switch (kind) {
  case TileSwizzle::Dim::Kind::Internal:
    return "Internal";
  case TileSwizzle::Dim::Kind::CrossThread:
    return "CrossThread";
  case TileSwizzle::Dim::Kind::CrossIntrinsic:
    return "CrossIntrinsic";
  default:
    assert(false && "unhandled enum value");
  }
  return "";
}

std::optional<TileSwizzle::Dim::Kind>
convertStringToSwizzleKind(StringRef str) {
  if (str == "Internal") {
    return TileSwizzle::Dim::Kind::Internal;
  }
  if (str == "CrossThread") {
    return TileSwizzle::Dim::Kind::CrossThread;
  }
  if (str == "CrossIntrinsic") {
    return TileSwizzle::Dim::Kind::CrossIntrinsic;
  }
  return std::nullopt;
}

std::string convertSymbolicMultiplierToString(
    TileSwizzle::Dim::SymbolicMultiplier symbolicMultiplier) {
  switch (symbolicMultiplier) {
  case TileSwizzle::Dim::SymbolicMultiplier::One:
    return "One";
  case TileSwizzle::Dim::SymbolicMultiplier::ArmSveVLIn128bitUnits:
    return "ArmSveVLIn128bitUnits";
  case TileSwizzle::Dim::SymbolicMultiplier::RiscvVlenIn64bitUnits:
    return "RiscvVlenIn64bitUnits";
  }
  assert(false && "unhandled enum value");
  return "";
}

std::optional<TileSwizzle::Dim::SymbolicMultiplier>
convertStringToSymbolicMultiplier(StringRef str) {
  if (str == "One") {
    return TileSwizzle::Dim::SymbolicMultiplier::One;
  }
  if (str == "ArmSveVLIn128bitUnits") {
    return TileSwizzle::Dim::SymbolicMultiplier::ArmSveVLIn128bitUnits;
  }
  if (str == "RiscvVlenIn64bitUnits") {
    return TileSwizzle::Dim::SymbolicMultiplier::RiscvVlenIn64bitUnits;
  }
  return std::nullopt;
}

static ArrayAttr swizzleDimToArrayAttr(MLIRContext *ctx, TileSwizzle::Dim dim) {
  Builder b(ctx);
  SmallVector<Attribute> attrs;
  attrs.push_back(b.getStringAttr(convertSwizzleKindToString(dim.kind())));
  attrs.push_back(b.getI16IntegerAttr(dim.size()));
  if (dim.kind() == TileSwizzle::Dim::Kind::CrossThread) {
    attrs.push_back(b.getI8IntegerAttr(dim.distributionFactor()));
  }
  if (dim.kind() == TileSwizzle::Dim::Kind::Internal) {
    attrs.push_back(b.getStringAttr(
        convertSymbolicMultiplierToString(dim.symbolicMultiplier())));
  }
  return b.getArrayAttr(attrs);
}

static std::optional<TileSwizzle::Dim> arrayAttrToSwizzleDim(Attribute attr) {
  auto arrayAttr = dyn_cast<ArrayAttr>(attr);
  if (!arrayAttr) {
    return std::nullopt;
  }
  ArrayRef<Attribute> attrs = arrayAttr.getValue();
  if (attrs.size() < 2) {
    return std::nullopt;
  }
  auto kindAttr = dyn_cast<StringAttr>(attrs[0]);
  auto sizeAttr = dyn_cast<IntegerAttr>(attrs[1]);
  if (!kindAttr || !sizeAttr) {
    return std::nullopt;
  }
  std::optional<TileSwizzle::Dim::Kind> maybeKind =
      convertStringToSwizzleKind(kindAttr.getValue());
  if (!maybeKind) {
    return std::nullopt;
  }
  const int64_t size = sizeAttr.getInt();
  if (size <= 0 || size > std::numeric_limits<int16_t>::max()) {
    return std::nullopt;
  }
  if (maybeKind.value() == TileSwizzle::Dim::Kind::Internal) {
    TileSwizzle::Dim::SymbolicMultiplier symbolicMultiplier =
        TileSwizzle::Dim::SymbolicMultiplier::One;
    if (attrs.size() > 2) {
      auto symbolicMultiplierAttr = dyn_cast<StringAttr>(attrs[2]);
      if (!symbolicMultiplierAttr) {
        return std::nullopt;
      }
      if (auto maybeSymbolicMultiplier = convertStringToSymbolicMultiplier(
              symbolicMultiplierAttr.getValue())) {
        symbolicMultiplier = maybeSymbolicMultiplier.value();
      }
    }
    return TileSwizzle::Dim::internal(size, symbolicMultiplier);
  }
  if (maybeKind.value() == TileSwizzle::Dim::Kind::CrossIntrinsic) {
    return TileSwizzle::Dim::crossIntrinsic(size);
  }
  if (maybeKind.value() == TileSwizzle::Dim::Kind::CrossThread) {
    int64_t distributionFactor = 1;
    if (attrs.size() > 2) {
      auto distributionFactorAttr = dyn_cast<IntegerAttr>(attrs[2]);
      if (!distributionFactorAttr) {
        return std::nullopt;
      }
      distributionFactor = distributionFactorAttr.getInt();
      if (distributionFactor <= 0 ||
          distributionFactor > std::numeric_limits<int8_t>::max()) {
        return std::nullopt;
      }
    }
    return TileSwizzle::Dim::crossThread(size, distributionFactor);
  }
  return std::nullopt;
}

DictionaryAttr serializeTileSwizzle(MLIRContext *ctx,
                                    const TileSwizzle &swizzle) {
  Builder b(ctx);
  SmallVector<NamedAttribute> items;

  SmallVector<Attribute> expandShape;
  for (auto expandConfig : swizzle.expandShape()) {
    Attribute expandAttr = b.getArrayAttr(
        llvm::map_to_vector(expandConfig, [&](TileSwizzle::Dim dim) {
          return cast<Attribute>(swizzleDimToArrayAttr(ctx, dim));
        }));
    expandShape.push_back(expandAttr);
  }

  items.emplace_back(b.getStringAttr("expandShape"),
                     b.getArrayAttr(expandShape));
  items.emplace_back(b.getStringAttr("permutation"),
                     b.getI64ArrayAttr(swizzle.permutation()));

  return b.getDictionaryAttr(items);
}

std::optional<TileSwizzle> deserializeTileSwizzle(DictionaryAttr attr) {
  TileSwizzle swizzle;

  auto expandShapeAttr = attr.getNamed("expandShape");
  if (!expandShapeAttr) {
    return std::nullopt;
  }
  auto expandShapeArrayAttr = dyn_cast<ArrayAttr>(expandShapeAttr->getValue());
  if (!expandShapeArrayAttr) {
    return std::nullopt;
  }

  for (auto expandConfig : expandShapeArrayAttr.getAsRange<ArrayAttr>()) {
    TileSwizzle::ExpandShapeDimVectorType vec;
    for (auto dimAttr : expandConfig.getAsRange<ArrayAttr>()) {
      auto maybeDim = arrayAttrToSwizzleDim(dimAttr);
      if (!maybeDim) {
        return std::nullopt;
      }
      vec.push_back(maybeDim.value());
    }
    swizzle.expandShape().push_back(vec);
  }

  auto permAttr = attr.getNamed("permutation");
  if (!permAttr || !isa<ArrayAttr>(permAttr->getValue())) {
    return std::nullopt;
  }
  swizzle.permutation() =
      extractFromIntegerArrayAttr<int64_t>(permAttr->getValue());

  return swizzle;
}

DictionaryAttr serializeEncodingInfo(MLIRContext *ctx,
                                     const MaterializeEncodingInfo &info) {
  Builder b(ctx);
  SmallVector<NamedAttribute> items;
  items.emplace_back(b.getStringAttr("innerDimsPos"),
                     b.getI64ArrayAttr(info.innerDimsPos));
  items.emplace_back(b.getStringAttr("innerTileSizes"),
                     b.getI64ArrayAttr(info.innerTileSizes));
  items.emplace_back(b.getStringAttr("outerDimsPerm"),
                     b.getI64ArrayAttr(info.outerDimsPerm));
  if (info.swizzle) {
    items.emplace_back(b.getStringAttr("swizzle"),
                       serializeTileSwizzle(ctx, info.swizzle.value()));
  }
  if (info.scalableTiles) {
    items.emplace_back(b.getStringAttr("scalableTiles"),
                       b.getBoolArrayAttr(info.scalableTiles.value()));
  }

  return b.getDictionaryAttr(items);
}

std::optional<MaterializeEncodingInfo>
deserializeEncodingInfo(DictionaryAttr attr) {
  MaterializeEncodingInfo info;

#define extractArrayAttrItem(name)                                             \
  {                                                                            \
    auto value = attr.getNamed(#name);                                         \
    if (!value || !isa<ArrayAttr>(value->getValue())) {                        \
      return std::nullopt;                                                     \
    }                                                                          \
    info.name = extractFromIntegerArrayAttr<int64_t>(value->getValue());       \
  }

  extractArrayAttrItem(innerDimsPos);
  extractArrayAttrItem(innerTileSizes);
  extractArrayAttrItem(outerDimsPerm);
#undef extractArrayAttrItem

  if (attr.contains("swizzle")) {
    auto dictAttr =
        dyn_cast<DictionaryAttr>(attr.getNamed("swizzle")->getValue());
    if (!dictAttr) {
      return std::nullopt;
    }
    info.swizzle = deserializeTileSwizzle(dictAttr);
    if (!info.swizzle) {
      return std::nullopt;
    }
  }
  if (attr.contains("scalableTiles")) {
    auto value = attr.getNamed("scalableTiles");
    if (!value || !isa<ArrayAttr>(value->getValue())) {
      return std::nullopt;
    }
    ScalableTileFlags res = llvm::map_to_vector(
        cast<ArrayAttr>(value->getValue()),
        [](Attribute a) { return cast<BoolAttr>(a).getValue(); });
    info.scalableTiles = std::move(res);
  }

  return info;
}

bool isIdentityLayout(const MaterializeEncodingInfo &info) {
  // It is not an identity layout if swizzle is present. The swizzle and
  // scalableTiles are optional variables. User should not set the fields when
  // they do not need them.
  return info.innerDimsPos.empty() && info.innerTileSizes.empty() &&
         info.outerDimsPerm.empty() && !info.swizzle && !info.scalableTiles;
}

SmallVector<int64_t>
getExpandedTileShape(const TileSwizzle::ExpandShapeType &expandShape) {
  SmallVector<int64_t> result;
  for (auto e : expandShape) {
    for (auto d : e) {
      result.push_back(d.size());
    }
  }
  return result;
}

/// Returns the EncodingContractionLikeDimInfo for an encoding with scaled
/// contraction user_indexing_maps, or failure if the scaled contraction
/// dimensions can not be inferred.
static FailureOr<EncodingContractionLikeDimInfo>
getScaledContractionLikeDimInfo(Encoding::EncodingAttr encoding) {
  FailureOr<IREE::LinalgExt::ScaledContractionDimensions> maybeScaledCDims =
      Encoding::getEncodingScaledContractionDims(encoding);
  if (failed(maybeScaledCDims)) {
    return failure();
  }
  IREE::LinalgExt::ScaledContractionDimensions scaledCDims =
      maybeScaledCDims.value();
  EncodingContractionLikeDimInfo dimInfo;
  assert(scaledCDims.m.size() <= 1 && scaledCDims.n.size() <= 1 &&
         scaledCDims.k.size() == 1 && scaledCDims.batch.size() <= 1 &&
         scaledCDims.kB.size() == 1 &&
         "Expected at most one M, N, K, Kb, and Batch dimension");
  int64_t operandIdx = encoding.getOperandIndex().getInt();
  bool isLhs = operandIdx == IREE::Encoding::SCALED_MATMUL_LHS;
  bool isRhs = operandIdx == IREE::Encoding::SCALED_MATMUL_RHS;
  bool isLhsScales = operandIdx == IREE::Encoding::SCALED_MATMUL_LHS_SCALES;
  bool isRhsScales = operandIdx == IREE::Encoding::SCALED_MATMUL_RHS_SCALES;
  bool isResult = operandIdx == IREE::Encoding::SCALED_MATMUL_RESULT;
  if (!scaledCDims.batch.empty()) {
    dimInfo.batchDim = {/*shouldHaveDim=*/true,
                        encoding.mapDimToOperandIndex(scaledCDims.batch[0])};
  }
  if (!scaledCDims.m.empty()) {
    dimInfo.mDim = {/*shouldHaveDim=*/isLhs || isResult,
                    encoding.mapDimToOperandIndex(scaledCDims.m[0])};
  }
  if (!scaledCDims.n.empty()) {
    dimInfo.nDim = {/*shouldHaveDim=*/isRhs || isResult,
                    encoding.mapDimToOperandIndex(scaledCDims.n[0])};
  }
  dimInfo.kDim = {/*shouldHaveDim=*/isLhs || isRhs || isLhsScales ||
                      isRhsScales,
                  encoding.mapDimToOperandIndex(scaledCDims.k[0])};
  dimInfo.kBDim = {/*shouldHaveDim=*/isLhs || isRhs,
                   encoding.mapDimToOperandIndex(scaledCDims.kB[0])};
  return dimInfo;
}

/// Returns the EncodingContractionLikeDimInfo for an encoding with contraction
/// user_indexing_maps, or failure if the contraction dimensions can not be
/// inferred.
static FailureOr<EncodingContractionLikeDimInfo>
getContractionLikeDimInfo(Encoding::EncodingAttr encoding) {
  FailureOr<linalg::ContractionDimensions> maybeCDims =
      Encoding::getEncodingContractionDims(encoding);
  if (failed(maybeCDims)) {
    return failure();
  }
  linalg::ContractionDimensions cDims = maybeCDims.value();
  EncodingContractionLikeDimInfo dimInfo;
  assert(cDims.m.size() <= 1 && cDims.n.size() <= 1 && cDims.k.size() == 1 &&
         cDims.batch.size() <= 1 &&
         "Expected at most one M, N, K, and Batch dimension");
  int64_t operandIdx = encoding.getOperandIndex().getInt();
  bool isLhs = operandIdx == IREE::Encoding::MATMUL_LHS;
  bool isRhs = operandIdx == IREE::Encoding::MATMUL_RHS;
  bool isResult = operandIdx == IREE::Encoding::MATMUL_RESULT;
  if (!cDims.batch.empty()) {
    dimInfo.batchDim = {/*shouldHaveDim=*/true,
                        encoding.mapDimToOperandIndex(cDims.batch[0])};
  }
  if (!cDims.m.empty()) {
    dimInfo.mDim = {/*shouldHaveDim=*/isLhs || isResult,
                    encoding.mapDimToOperandIndex(cDims.m[0])};
  }
  if (!cDims.n.empty()) {
    dimInfo.nDim = {/*shouldHaveDim=*/isRhs || isResult,
                    encoding.mapDimToOperandIndex(cDims.n[0])};
  }
  dimInfo.kDim = {/*shouldHaveDim=*/isLhs || isRhs,
                  encoding.mapDimToOperandIndex(cDims.k[0])};
  return dimInfo;
}

FailureOr<EncodingContractionLikeDimInfo>
getEncodingContractionLikeDims(Encoding::EncodingAttr encoding) {
  FailureOr<EncodingContractionLikeDimInfo> maybeDimInfo =
      getContractionLikeDimInfo(encoding);
  if (succeeded(maybeDimInfo)) {
    return maybeDimInfo.value();
  }
  return getScaledContractionLikeDimInfo(encoding);
}

FailureOr<MaterializeEncodingInfo>
getEncodingInfoForMatmul(Encoding::EncodingAttr encoding, TileMxNxK tileMxNxK) {
  return getEncodingInfoForMatmul(
      encoding, TileMxNxKxKb{tileMxNxK.M, tileMxNxK.N, tileMxNxK.K});
}

FailureOr<MaterializeEncodingInfo>
getEncodingInfoForMatmul(Encoding::EncodingAttr encoding,
                         TileMxNxKxKb tileMxNxKxKb) {
  FailureOr<EncodingContractionLikeDimInfo> maybeDimInfo =
      getEncodingContractionLikeDims(encoding);
  if (failed(maybeDimInfo)) {
    return failure();
  }
  std::optional<unsigned> batchDim = maybeDimInfo->batchDim.operandIdx;
  std::optional<unsigned> mDim = maybeDimInfo->mDim.operandIdx;
  std::optional<unsigned> nDim = maybeDimInfo->nDim.operandIdx;
  std::optional<unsigned> kDim = maybeDimInfo->kDim.operandIdx;
  std::optional<unsigned> kBDim = maybeDimInfo->kBDim.operandIdx;
  MaterializeEncodingInfo encodingInfo;
  if (batchDim.has_value()) {
    encodingInfo.outerDimsPerm.push_back(batchDim.value());
  }
  if (mDim.has_value()) {
    encodingInfo.outerDimsPerm.push_back(mDim.value());
    encodingInfo.innerDimsPos.push_back(mDim.value());
    encodingInfo.innerTileSizes.push_back(tileMxNxKxKb.M);
  }
  if (nDim.has_value()) {
    encodingInfo.outerDimsPerm.push_back(nDim.value());
    encodingInfo.innerDimsPos.push_back(nDim.value());
    encodingInfo.innerTileSizes.push_back(tileMxNxKxKb.N);
  }
  if (kDim.has_value()) {
    encodingInfo.outerDimsPerm.push_back(kDim.value());
    encodingInfo.innerDimsPos.push_back(kDim.value());
    encodingInfo.innerTileSizes.push_back(tileMxNxKxKb.K);
  }
  if (kBDim.has_value()) {
    encodingInfo.outerDimsPerm.push_back(kBDim.value());
    encodingInfo.innerDimsPos.push_back(kBDim.value());
    encodingInfo.innerTileSizes.push_back(tileMxNxKxKb.KB);
  }
  return encodingInfo;
}

FailureOr<MaterializeEncodingInfo>
getEncodingInfoForConv(Encoding::EncodingAttr encoding, TileOCxIC tile) {
  int64_t operandIdx = encoding.getOperandIndex().getInt();
  SmallVector<AffineMap> maps = encoding.getRootMaps();

  FailureOr<linalg::ConvolutionDimensions> cDims =
      linalg::inferConvolutionDims(maps);
  if (failed(cDims)) {
    return failure();
  }

  // Data tiling requires both input and output channel dimensions.
  if (cDims->inputChannel.empty() || cDims->outputChannel.empty()) {
    return failure();
  }

  // Grouped/depthwise convolutions are not supported. A depth dimension
  // appears as a bare dim in the input map and would be misclassified as
  // an output image dimension by the position inference below.
  if (!cDims->depth.empty()) {
    return failure();
  }

  // Map classified loop dims to tensor positions for this operand.
  //
  // A loop dimension can be mapped to a tensor position only if it appears
  // as a bare dimension in the operand's indexing map. Dimensions that occur
  // only inside a compound affine expression have no single tensor position
  // and cannot be recovered this way.
  //
  // For example: linalg.conv_2d_nhwc_hwcf has input indexing map
  //   (n, oh + fh, ow + fw, ic)
  // where the loop dimensions are
  //   (n, oh, ow, oc, fh, fw, ic) = (0, 1, 2, 3, 4, 5, 6).
  // Only n and ic appear as bare dimensions, at tensor positions 0 and 3.
  // The outputImage dimensions (oh, ow) appear only in compound expressions, so
  // they cannot be recovered here.
  auto collectBarePositions =
      [&encoding](ArrayRef<unsigned> loopDims) -> SmallVector<int64_t> {
    SmallVector<int64_t> positions;
    for (unsigned d : loopDims) {
      if (auto pos = encoding.mapDimToOperandIndex(d)) {
        positions.push_back(static_cast<int64_t>(*pos));
      }
    }
    return positions;
  };

  // For the input operand, recover the outputImage tensor positions.
  //
  // From the example above, the known positions are {0, 3}, so the remaining
  // tensor positions {1, 2} correspond to the outputImage dimensions.
  auto collectRemainingPositions =
      [](int64_t rank,
         ArrayRef<int64_t> knownPositions) -> SmallVector<int64_t> {
    llvm::SmallDenseSet<int64_t> known(knownPositions.begin(),
                                       knownPositions.end());
    SmallVector<int64_t> remaining;
    for (int64_t i = 0; i < rank; ++i) {
      if (!known.contains(i)) {
        remaining.push_back(i);
      }
    }
    return remaining;
  };

  SmallVector<int64_t> batchPos = collectBarePositions(cDims->batch);
  SmallVector<int64_t> ocPos = collectBarePositions(cDims->outputChannel);
  SmallVector<int64_t> flPos = collectBarePositions(cDims->filterLoop);
  SmallVector<int64_t> icPos = collectBarePositions(cDims->inputChannel);

  MaterializeEncodingInfo info;

  if (operandIdx == Encoding::CONV_IN) {
    if (icPos.empty()) {
      return failure();
    }
    int64_t rank = maps[operandIdx].getNumResults();
    SmallVector<int64_t> knownInputPos;
    knownInputPos.append(batchPos);
    knownInputPos.append(icPos);
    SmallVector<int64_t> outputImagePosInInput =
        collectRemainingPositions(rank, knownInputPos);

    SmallVector<int64_t> canonicalOrder;
    canonicalOrder.append(batchPos);
    canonicalOrder.append(icPos);
    canonicalOrder.append(outputImagePosInInput);

    info.outerDimsPerm = canonicalOrder;
    info.innerDimsPos = {icPos[0]};
    info.innerTileSizes = {tile.IC};
  } else if (operandIdx == Encoding::CONV_FILTER) {
    if (ocPos.empty() || icPos.empty()) {
      return failure();
    }
    SmallVector<int64_t> canonicalOrder;
    canonicalOrder.append(ocPos);
    canonicalOrder.append(icPos);
    canonicalOrder.append(flPos);

    info.outerDimsPerm = canonicalOrder;
    info.innerDimsPos = {icPos[0], ocPos[0]};
    info.innerTileSizes = {tile.IC, tile.OC};
  } else if (operandIdx == Encoding::CONV_OUT) {
    if (ocPos.empty()) {
      return failure();
    }
    SmallVector<int64_t> outputImagePosInOutput =
        collectBarePositions(cDims->outputImage);

    SmallVector<int64_t> canonicalOrder;
    canonicalOrder.append(batchPos);
    canonicalOrder.append(ocPos);
    canonicalOrder.append(outputImagePosInOutput);

    info.outerDimsPerm = canonicalOrder;
    info.innerDimsPos = {ocPos[0]};
    info.innerTileSizes = {tile.OC};
  } else {
    return failure();
  }

  return info;
}

DataTiledConvIterationSpace
getDataTiledConvIterationSpace(MLIRContext *ctx, ArrayRef<int64_t> strides,
                               ArrayRef<int64_t> dilations) {
  assert(strides.size() == 2 && dilations.size() == 2 &&
         "expected 2D convolution strides/dilations");
  AffineExpr e0, e1, e2, e3, e4, e5, e6, e7, e8;
  bindDims(ctx, e0, e1, e2, e3, e4, e5, e6, e7, e8);

  DataTiledConvIterationSpace space;
  space.indexingMaps = {
      // input: [N, IC/c0, H, W, c0]
      AffineMap::get(9, 0,
                     {e0, e4, e2 * strides[0] + e5 * dilations[0],
                      e3 * strides[1] + e6 * dilations[1], e8},
                     ctx),
      // filter: [OC/k0, IC/c0, FH, FW, c0, k0]
      AffineMap::get(9, 0, {e1, e4, e5, e6, e8, e7}, ctx),
      // output: [N, OC/k0, OH, OW, k0]
      AffineMap::get(9, 0, {e0, e1, e2, e3, e7}, ctx),
  };
  space.iteratorTypes = {
      utils::IteratorType::parallel,  // d0 = n
      utils::IteratorType::parallel,  // d1 = oc_outer
      utils::IteratorType::parallel,  // d2 = oh
      utils::IteratorType::parallel,  // d3 = ow
      utils::IteratorType::reduction, // d4 = ic_outer
      utils::IteratorType::reduction, // d5 = fh
      utils::IteratorType::reduction, // d6 = fw
      utils::IteratorType::parallel,  // d7 = oc_inner (k0)
      utils::IteratorType::reduction, // d8 = ic_inner (c0)
  };
  return space;
}

/// Recognize the data-tiled convolution generic emitted by encoding
/// materialization, identified by its iterator types [P,P,P,P, R,R,R, P,R],
/// operand ranks (input 5, filter 6, output 5), indexing maps, and
/// multiply-accumulate body.
bool isDataTiledConvGeneric(Operation *op) {
  auto genericOp = dyn_cast<linalg::GenericOp>(op);
  if (!genericOp) {
    return false;
  }
  using IT = utils::IteratorType;
  SmallVector<IT> iterTypes = genericOp.getIteratorTypesArray();
  SmallVector<IT> expected = {IT::parallel,  IT::parallel,  IT::parallel,
                              IT::parallel,  IT::reduction, IT::reduction,
                              IT::reduction, IT::parallel,  IT::reduction};
  if (iterTypes.size() != 9 || !llvm::equal(iterTypes, expected)) {
    return false;
  }

  if (genericOp.getNumDpsInputs() != 2 || genericOp.getNumDpsInits() != 1) {
    return false;
  }
  auto inputType = dyn_cast<RankedTensorType>(
      genericOp.getDpsInputOperand(0)->get().getType());
  auto filterType = dyn_cast<RankedTensorType>(
      genericOp.getDpsInputOperand(1)->get().getType());
  auto outputType = dyn_cast<RankedTensorType>(
      genericOp.getDpsInitOperand(0)->get().getType());
  if (!inputType || !filterType || !outputType) {
    return false;
  }
  if (inputType.getRank() != 5 || filterType.getRank() != 6 ||
      outputType.getRank() != 5) {
    return false;
  }

  FailureOr<linalg::ConvolutionDimensions> cDims =
      linalg::inferConvolutionDims(genericOp);
  if (failed(cDims) || cDims->strides.size() != 2 ||
      cDims->dilations.size() != 2) {
    return false;
  }

  // Require the maps and iterator types to be exactly what the encoding
  // materialization emits for this op's strides/dilations.
  DataTiledConvIterationSpace space = getDataTiledConvIterationSpace(
      genericOp.getContext(), cDims->strides, cDims->dilations);
  if (genericOp.getIndexingMapsArray() != space.indexingMaps ||
      genericOp.getIteratorTypesArray() != space.iteratorTypes) {
    return false;
  }

  return linalg::detail::isContractionBody(
      *genericOp.getBlock(),
      [](Operation *mul, Operation *add) {
        return isa<arith::MulFOp>(mul) && isa<arith::AddFOp>(add);
      },
      llvm::nulls());
}
//===----------------------------------------------------------------------===//
// Packed Q5_0 GEMM generic matcher.
//===----------------------------------------------------------------------===//

/// True if `v` is an integer constant equal to `c`.
static bool isConst(Value v, int64_t c) {
  std::optional<int64_t> value = getConstantIntValue(v);
  return value && *value == c;
}

/// True if `v` = ExtOp(arg) (e.g. extf of the f16 block argument).
template <typename ExtOp>
static bool isExtOf(Value v, Value arg) {
  auto ext = v.getDefiningOp<ExtOp>();
  return ext && ext.getIn() == arg;
}

/// True if `v` = (kk) where kk = index_cast(linalg.index kkDim) : i32.
static bool isKK(Value v, unsigned kkDim) {
  auto cast = v.getDefiningOp<arith::IndexCastOp>();
  if (!cast || !cast.getType().isSignlessInteger(32)) {
    return false;
  }
  auto index = cast.getIn().getDefiningOp<linalg::IndexOp>();
  return index && index.getDim() == kkDim;
}

/// The body must compute (operands in exactly this order):
///   nibble = (extui(qs) >> ((kk >> 2) & 4)) & 15
///   hbitUp = ((extui(qh) >> (kk & 7)) & 1) << 4
///   w      = sitofp((nibble | hbitUp) - 16) * extf(d)
///   out'   = (extf(a) * w) + out
static bool matchPackedQ5_0Body(Block &block, unsigned kkDim) {
  if (block.getNumArguments() != 5) {
    return false;
  }
  Value a = block.getArgument(0);
  Value d = block.getArgument(1);
  Value qh = block.getArgument(2);
  Value qs = block.getArgument(3);
  Value out = block.getArgument(4);
  auto yield = dyn_cast<linalg::YieldOp>(block.getTerminator());
  if (!yield || yield.getNumOperands() != 1) {
    return false;
  }

  // out' = (extf(a) * w) + out
  auto add = yield.getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!add || add.getRhs() != out) {
    return false;
  }
  auto mulAW = add.getLhs().getDefiningOp<arith::MulFOp>();
  if (!mulAW || !isExtOf<arith::ExtFOp>(mulAW.getLhs(), a)) {
    return false;
  }
  // w = sitofp(q - 16) * extf(d)
  auto mulW = mulAW.getRhs().getDefiningOp<arith::MulFOp>();
  if (!mulW || !isExtOf<arith::ExtFOp>(mulW.getRhs(), d)) {
    return false;
  }
  auto toFp = mulW.getLhs().getDefiningOp<arith::SIToFPOp>();
  if (!toFp) {
    return false;
  }
  auto sub = toFp.getIn().getDefiningOp<arith::SubIOp>();
  if (!sub || !isConst(sub.getRhs(), 16)) {
    return false;
  }
  // q = nibble | hbitUp
  auto orOp = sub.getLhs().getDefiningOp<arith::OrIOp>();
  if (!orOp) {
    return false;
  }

  // nibble = (extui(qs) >> shift) & 15
  auto and15 = orOp.getLhs().getDefiningOp<arith::AndIOp>();
  if (!and15 || !isConst(and15.getRhs(), 15)) {
    return false;
  }
  auto qsShift = and15.getLhs().getDefiningOp<arith::ShRUIOp>();
  if (!qsShift || !isExtOf<arith::ExtUIOp>(qsShift.getLhs(), qs)) {
    return false;
  }
  // shift = (kk >> 2) & 4   (0 for weights 0..15, 4 for weights 16..31)
  auto and4 = qsShift.getRhs().getDefiningOp<arith::AndIOp>();
  if (!and4 || !isConst(and4.getRhs(), 4)) {
    return false;
  }
  auto kkShr2 = and4.getLhs().getDefiningOp<arith::ShRUIOp>();
  if (!kkShr2 || !isKK(kkShr2.getLhs(), kkDim) ||
      !isConst(kkShr2.getRhs(), 2)) {
    return false;
  }

  // hbitUp = ((extui(qh) >> (kk & 7)) & 1) << 4
  auto shl4 = orOp.getRhs().getDefiningOp<arith::ShLIOp>();
  if (!shl4 || !isConst(shl4.getRhs(), 4)) {
    return false;
  }
  auto hAnd1 = shl4.getLhs().getDefiningOp<arith::AndIOp>();
  if (!hAnd1 || !isConst(hAnd1.getRhs(), 1)) {
    return false;
  }
  auto qhShift = hAnd1.getLhs().getDefiningOp<arith::ShRUIOp>();
  if (!qhShift || !isExtOf<arith::ExtUIOp>(qhShift.getLhs(), qh)) {
    return false;
  }
  auto pos = qhShift.getRhs().getDefiningOp<arith::AndIOp>();
  return pos && isKK(pos.getLhs(), kkDim) && isConst(pos.getRhs(), 7);
}

/// Expected indexing maps for the packed Q5_0 generic with the given unit
/// outer loops folded away. Loop order is always the canonical order with the
/// folded loops removed: m1, n1, m0, n0, k1, kk.
static SmallVector<AffineMap> getPackedQ5_0ExpectedMaps(MLIRContext *ctx,
                                                        bool hasM1,
                                                        bool hasM0) {
  AffineExpr e0, e1, e2, e3, e4, e5;
  bindDims(ctx, e0, e1, e2, e3, e4, e5);
  if (hasM1 && hasM0) {
    // e0=m1 e1=n1 e2=m0 e3=n0 e4=k1 e5=kk.
    return {
        AffineMap::get(6, 0, {e0, e4, e2, e5}, ctx),
        AffineMap::get(6, 0, {e1, e4, e3, e5.floorDiv(32)}, ctx),
        AffineMap::get(6, 0, {e1, e4, e3, e5.floorDiv(8)}, ctx),
        AffineMap::get(6, 0,
                       {e1, e4, e3, e5.floorDiv(32) * 16 + e5 % 16}, ctx),
        AffineMap::get(6, 0, {e0, e1, e2, e3}, ctx),
    };
  }
  if (hasM1) {
    // e0=m1 e1=n1 e2=n0 e3=k1 e4=kk.
    return {
        AffineMap::get(5, 0, {e0, e3, e4}, ctx),
        AffineMap::get(5, 0, {e1, e3, e2, e4.floorDiv(32)}, ctx),
        AffineMap::get(5, 0, {e1, e3, e2, e4.floorDiv(8)}, ctx),
        AffineMap::get(5, 0, {e1, e3, e2, e4.floorDiv(32) * 16 + e4 % 16},
                       ctx),
        AffineMap::get(5, 0, {e0, e1, e2}, ctx),
    };
  }
  if (hasM0) {
    // e0=n1 e1=m0 e2=n0 e3=k1 e4=kk.
    return {
        AffineMap::get(5, 0, {e3, e1, e4}, ctx),
        AffineMap::get(5, 0, {e0, e3, e2, e4.floorDiv(32)}, ctx),
        AffineMap::get(5, 0, {e0, e3, e2, e4.floorDiv(8)}, ctx),
        AffineMap::get(5, 0, {e0, e3, e2, e4.floorDiv(32) * 16 + e4 % 16},
                       ctx),
        AffineMap::get(5, 0, {e0, e1, e2}, ctx),
    };
  }
  // e0=n1 e1=n0 e2=k1 e3=kk.
  return {
      AffineMap::get(4, 0, {e2, e3}, ctx),
      AffineMap::get(4, 0, {e0, e2, e1, e3.floorDiv(32)}, ctx),
      AffineMap::get(4, 0, {e0, e2, e1, e3.floorDiv(8)}, ctx),
      AffineMap::get(4, 0, {e0, e2, e1, e3.floorDiv(32) * 16 + e3 % 16}, ctx),
      AffineMap::get(4, 0, {e0, e1}, ctx),
  };
}

static std::optional<PackedQ5_0GenericInfo>
matchPackedQ5_0GenericCandidate(linalg::GenericOp genericOp, bool hasM1,
                                bool hasM0) {
  // Loops: m1?, n1?, m0?, n0?, k1, kk; the last two are reductions.
  int64_t numLoops = genericOp.getNumLoops();
  SmallVector<AffineMap> expectedMaps =
      getPackedQ5_0ExpectedMaps(genericOp.getContext(), hasM1, hasM0);
  if (expectedMaps.size() != 5 ||
      expectedMaps[0].getNumDims() != numLoops) {
    return std::nullopt;
  }
  using IT = utils::IteratorType;
  SmallVector<IT> expectedIterTypes(numLoops, IT::parallel);
  expectedIterTypes[numLoops - 2] = IT::reduction;
  expectedIterTypes[numLoops - 1] = IT::reduction;
  if (genericOp.getIteratorTypesArray() != expectedIterTypes) {
    return std::nullopt;
  }
  if (genericOp.getIndexingMapsArray() != expectedMaps) {
    return std::nullopt;
  }

  // Operands: a, d, qh, qs in; out. Each rank must match its indexing map.
  if (genericOp.getNumDpsInputs() != 4 || genericOp.getNumDpsInits() != 1) {
    return std::nullopt;
  }
  SmallVector<RankedTensorType> types;
  for (auto [operand, map] :
       llvm::zip_equal(genericOp->getOpOperands(), expectedMaps)) {
    auto type = dyn_cast<RankedTensorType>(operand.get().getType());
    if (!type || type.getRank() != map.getNumResults()) {
      return std::nullopt;
    }
    types.push_back(type);
  }
  RankedTensorType aType = types[0], dType = types[1], qhType = types[2],
                   qsType = types[3], outType = types[4];

  // Element types: f16 activations and scales, i8 bytes, f32 accumulator.
  if (!aType.getElementType().isF16() || !dType.getElementType().isF16() ||
      !qhType.getElementType().isSignlessInteger(8) ||
      !qsType.getElementType().isSignlessInteger(8) ||
      !outType.getElementType().isF32()) {
    return std::nullopt;
  }

  // The D/QH/QS operands keep their packed rank; only unit M loops fold.
  if (dType.getRank() != 4 || qhType.getRank() != 4 ||
      qsType.getRank() != 4) {
    return std::nullopt;
  }

  // Tile (inner) sizes: static, and K0 = 32*KB, qh has K0/8 bytes, qs K0/2.
  int64_t k0 = aType.getDimSize(aType.getRank() - 1);
  int64_t k1 = dType.getDimSize(1);
  int64_t n0 = qhType.getDimSize(2);
  if (ShapedType::isDynamic(k0) || ShapedType::isDynamic(k1) ||
      ShapedType::isDynamic(n0) || k0 % 32 != 0 || n0 <= 0 ||
      dType.getDimSize(3) != k0 / 32 ||
      qhType.getDimSize(3) != k0 / 8 || qsType.getDimSize(3) != k0 / 2 ||
      qhType.getDimSize(1) != k1 || qsType.getDimSize(1) != k1 ||
      dType.getDimSize(2) != n0 || qsType.getDimSize(2) != n0) {
    return std::nullopt;
  }

  // The activation K dim must line up with the other operands.
  int64_t aK1Idx = hasM1 ? 1 : 0;
  if (!ShapedType::isDynamic(aType.getDimSize(aK1Idx)) &&
      aType.getDimSize(aK1Idx) != k1) {
    return std::nullopt;
  }

  // Recover the inner M tile. With M0 folded it is exactly 1.
  int64_t m0 = 1;
  if (hasM0) {
    int64_t aM0Idx = hasM1 ? 2 : 1;
    m0 = aType.getDimSize(aM0Idx);
    if (ShapedType::isDynamic(m0) || m0 <= 0) {
      return std::nullopt;
    }
  }

  if (!matchPackedQ5_0Body(*genericOp.getBlock(), numLoops - 1)) {
    return std::nullopt;
  }
  return PackedQ5_0GenericInfo{hasM1, hasM0, m0};
}

std::optional<PackedQ5_0GenericInfo>
getPackedQ5_0GenericInfo(Operation *op) {
  auto genericOp = dyn_cast<linalg::GenericOp>(op);
  if (!genericOp) {
    return std::nullopt;
  }
  switch (genericOp.getNumLoops()) {
  case 6:
    return matchPackedQ5_0GenericCandidate(genericOp, /*hasM1=*/true,
                                           /*hasM0=*/true);
  case 5:
    if (auto info = matchPackedQ5_0GenericCandidate(genericOp, /*hasM1=*/true,
                                                    /*hasM0=*/false)) {
      return info;
    }
    return matchPackedQ5_0GenericCandidate(genericOp, /*hasM1=*/false,
                                           /*hasM0=*/true);
  case 4:
    return matchPackedQ5_0GenericCandidate(genericOp, /*hasM1=*/false,
                                           /*hasM0=*/false);
  default:
    return std::nullopt;
  }
}

bool isPackedQ5_0Generic(Operation *op) {
  return getPackedQ5_0GenericInfo(op).has_value();
}

} // namespace mlir::iree_compiler::IREE::Codegen
//affine dim expr,affine expr ,affine map