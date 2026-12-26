use crate::udf::MontyUDF;
use ballista_core::serde::{BallistaLogicalExtensionCodec, BallistaPhysicalExtensionCodec};
use datafusion::arrow::datatypes::{DataType, SchemaRef};
use datafusion::catalog::TableProvider;
use datafusion::common::TableReference;
use datafusion::common::{Result, exec_datafusion_err, exec_err};
use datafusion::datasource::file_format::FileFormatFactory;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{
    AggregateUDF, Extension, HigherOrderUDF, LogicalPlan, ScalarUDF, ScalarUDFImpl, WindowUDF,
};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::proto::{PhysicalExprDecodeCtx, PhysicalExprEncodeCtx};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_proto::logical_plan::LogicalExtensionCodec;
use datafusion_proto::physical_plan::{PhysicalExtensionCodec, PhysicalProtoConverterExtension};
use datafusion_proto::protobuf::{FromProtoError, ToProtoError};
use prost::Message;
use serde::UdfProto;
use std::sync::Arc;

/// Serializes [MontyUDF]s in logical plans, everything else is handled by ballista.
#[derive(Debug, Default)]
pub struct MontyLogicalCodec {
    inner: BallistaLogicalExtensionCodec,
}

impl LogicalExtensionCodec for MontyLogicalCodec {
    fn try_decode(&self, buf: &[u8], inputs: &[LogicalPlan], ctx: &TaskContext) -> Result<Extension> {
        self.inner.try_decode(buf, inputs, ctx)
    }

    fn try_encode(&self, node: &Extension, buf: &mut Vec<u8>) -> Result<()> {
        self.inner.try_encode(node, buf)
    }

    fn try_decode_table_provider(
        &self,
        buf: &[u8],
        table_ref: &TableReference,
        schema: SchemaRef,
        ctx: &TaskContext,
    ) -> Result<Arc<dyn TableProvider>> {
        self.inner.try_decode_table_provider(buf, table_ref, schema, ctx)
    }

    fn try_encode_table_provider(
        &self,
        table_ref: &TableReference,
        node: Arc<dyn TableProvider>,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        self.inner.try_encode_table_provider(table_ref, node, buf)
    }

    fn try_decode_file_format(&self, buf: &[u8], ctx: &TaskContext) -> Result<Arc<dyn FileFormatFactory>> {
        self.inner.try_decode_file_format(buf, ctx)
    }

    fn try_encode_file_format(&self, buf: &mut Vec<u8>, node: Arc<dyn FileFormatFactory>) -> Result<()> {
        self.inner.try_encode_file_format(buf, node)
    }

    fn try_decode_udf(&self, name: &str, buf: &[u8]) -> Result<Arc<ScalarUDF>> {
        log::debug!("logical::try_decode_udf - for function: {name}");
        if buf.is_empty() {
            self.inner.try_decode_udf(name, buf)
        } else {
            decode_udf(name, buf)
        }
    }

    fn try_encode_udf(&self, node: &ScalarUDF, buf: &mut Vec<u8>) -> Result<()> {
        log::debug!("logical::try_encode_udf - for function: {}", node.name());
        match node.inner().downcast_ref::<MontyUDF>() {
            Some(udf) => encode_udf(udf, buf),
            None => self.inner.try_encode_udf(node, buf),
        }
    }

    fn try_decode_higher_order_function(&self, name: &str, buf: &[u8]) -> Result<Arc<HigherOrderUDF>> {
        self.inner.try_decode_higher_order_function(name, buf)
    }

    fn try_encode_higher_order_function(&self, node: &HigherOrderUDF, buf: &mut Vec<u8>) -> Result<()> {
        self.inner.try_encode_higher_order_function(node, buf)
    }

    fn try_decode_udaf(&self, name: &str, buf: &[u8]) -> Result<Arc<AggregateUDF>> {
        self.inner.try_decode_udaf(name, buf)
    }

    fn try_encode_udaf(&self, node: &AggregateUDF, buf: &mut Vec<u8>) -> Result<()> {
        self.inner.try_encode_udaf(node, buf)
    }

    fn try_decode_udwf(&self, name: &str, buf: &[u8]) -> Result<Arc<WindowUDF>> {
        self.inner.try_decode_udwf(name, buf)
    }

    fn try_encode_udwf(&self, node: &WindowUDF, buf: &mut Vec<u8>) -> Result<()> {
        self.inner.try_encode_udwf(node, buf)
    }
}

/// Serializes [MontyUDF]s in physical plans, everything else is handled by ballista.
#[derive(Debug, Default)]
pub struct MontyPhysicalCodec {
    inner: BallistaPhysicalExtensionCodec,
}

impl PhysicalExtensionCodec for MontyPhysicalCodec {
    fn try_decode(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.inner.try_decode(buf, inputs, ctx, proto_converter)
    }

    fn try_encode(
        &self,
        node: Arc<dyn ExecutionPlan>,
        buf: &mut Vec<u8>,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<()> {
        self.inner.try_encode(node, buf, proto_converter)
    }

    fn try_decode_udf(&self, name: &str, buf: &[u8]) -> Result<Arc<ScalarUDF>> {
        log::debug!("physical::try_decode_udf - for function: {name}");
        if buf.is_empty() {
            self.inner.try_decode_udf(name, buf)
        } else {
            decode_udf(name, buf)
        }
    }

    fn try_encode_udf(&self, node: &ScalarUDF, buf: &mut Vec<u8>) -> Result<()> {
        log::debug!("physical::try_encode_udf - for function: {}", node.name());
        match node.inner().downcast_ref::<MontyUDF>() {
            Some(udf) => encode_udf(udf, buf),
            None => self.inner.try_encode_udf(node, buf),
        }
    }

    fn try_decode_higher_order_function(&self, name: &str, buf: &[u8]) -> Result<Arc<HigherOrderUDF>> {
        self.inner.try_decode_higher_order_function(name, buf)
    }

    fn try_encode_higher_order_function(&self, node: &HigherOrderUDF, buf: &mut Vec<u8>) -> Result<()> {
        self.inner.try_encode_higher_order_function(node, buf)
    }

    fn try_decode_expr(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn PhysicalExpr>],
        ctx: &PhysicalExprDecodeCtx<'_>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        self.inner.try_decode_expr(buf, inputs, ctx)
    }

    fn try_encode_expr(
        &self,
        node: &Arc<dyn PhysicalExpr>,
        buf: &mut Vec<u8>,
        ctx: &PhysicalExprEncodeCtx<'_>,
    ) -> Result<()> {
        self.inner.try_encode_expr(node, buf, ctx)
    }

    fn try_decode_udaf(&self, name: &str, buf: &[u8]) -> Result<Arc<AggregateUDF>> {
        self.inner.try_decode_udaf(name, buf)
    }

    fn try_encode_udaf(&self, node: &AggregateUDF, buf: &mut Vec<u8>) -> Result<()> {
        self.inner.try_encode_udaf(node, buf)
    }

    fn try_decode_udwf(&self, name: &str, buf: &[u8]) -> Result<Arc<WindowUDF>> {
        self.inner.try_decode_udwf(name, buf)
    }

    fn try_encode_udwf(&self, node: &WindowUDF, buf: &mut Vec<u8>) -> Result<()> {
        self.inner.try_encode_udwf(node, buf)
    }
}

fn decode_udf(name: &str, buf: &[u8]) -> Result<Arc<ScalarUDF>> {
    let proto = UdfProto::decode(buf).map_err(|e| exec_datafusion_err!("can't decode function '{name}': {e}"))?;
    if proto.source.is_empty() {
        return exec_err!("function '{name}' has no source, it has been sent by an incompatible client");
    }

    let volatility = proto.volatility().into();
    let return_type: DataType = proto
        .result_type
        .as_ref()
        .ok_or_else(|| exec_datafusion_err!("function '{name}' has no return type"))?
        .try_into()?;
    let input_types = proto
        .input_types
        .iter()
        .map(|t| t.try_into())
        .collect::<Result<Vec<DataType>, FromProtoError>>()?;

    let udf = MontyUDF::new_unchecked(name, &proto.source, input_types, return_type, volatility);
    Ok(Arc::new(ScalarUDF::from(udf)))
}

fn encode_udf(udf: &MontyUDF, buf: &mut Vec<u8>) -> Result<()> {
    let volatility: serde::Volatility = udf.signature().volatility.into();
    let input_types = udf
        .input_types()
        .iter()
        .map(|t| t.try_into())
        .collect::<Result<Vec<_>, ToProtoError>>()?;

    let proto = UdfProto {
        volatility: volatility.into(),
        input_types,
        result_type: Some(udf.result_type().try_into()?),
        source: udf.source().to_owned(),
    };
    proto
        .encode(buf)
        .map_err(|e| exec_datafusion_err!("can't encode function '{}': {e}", udf.name()))
}

pub mod serde {
    use datafusion_proto::protobuf::ArrowType;

    /// Function definition. Contains the source code, which is not executed
    /// until the function is invoked, and then only in the sandbox.
    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct UdfProto {
        #[prost(enumeration = "Volatility", tag = 1)]
        pub volatility: i32,
        #[prost(message, repeated, tag = 2)]
        pub input_types: Vec<ArrowType>,
        #[prost(message, optional, tag = 3)]
        pub result_type: Option<ArrowType>,
        // tag 5 has been used for pickled functions
        #[prost(string, tag = 6)]
        pub source: String,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, ::prost::Enumeration)]
    #[repr(i32)]
    pub enum Volatility {
        Volatile = 0,
        Immutable = 1,
        Stable = 2,
    }

    impl From<datafusion::logical_expr::Volatility> for Volatility {
        fn from(value: datafusion::logical_expr::Volatility) -> Self {
            match value {
                datafusion::logical_expr::Volatility::Immutable => Volatility::Immutable,
                datafusion::logical_expr::Volatility::Stable => Volatility::Stable,
                datafusion::logical_expr::Volatility::Volatile => Volatility::Volatile,
            }
        }
    }

    impl From<Volatility> for datafusion::logical_expr::Volatility {
        fn from(value: Volatility) -> Self {
            match value {
                Volatility::Volatile => datafusion::logical_expr::Volatility::Volatile,
                Volatility::Immutable => datafusion::logical_expr::Volatility::Immutable,
                Volatility::Stable => datafusion::logical_expr::Volatility::Stable,
            }
        }
    }
}
